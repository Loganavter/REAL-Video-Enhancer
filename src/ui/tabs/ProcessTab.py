import subprocess
import os
import time
import weakref
from typing import TYPE_CHECKING
from types import SimpleNamespace
from threading import Thread
import re

from PySide6 import QtGui
from PySide6.QtGui import QImage, QPixmap, QPainter, QPainterPath
from PySide6.QtCore import (
    QEvent,
    QObject,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    Qt,
    QThread,
    Slot,
)

from ...render.RenderQueue import RenderQueue
from ...render_jobs import fps_number
from ...render.render_log import (
    BuildHistory,
    LiveStatus,
    LogLine,
    RenderLogFilter,
    annotate_build_line,
    load_engine_build_history,
)
from ...preview.transport import telemetry
from ...ipc import shared_flag

from ..animation.AnimationHandler import AnimationHandler
from ..dialogs.QTcustom import (
    RegularQTPopup,
    UpdateGUIThread,
)
from ...preview.transport.channel import (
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
    STATUS_STATE_SHARED_MEMORY_ID,
    DisplayReader,
    format_eta,
)
from ...preview.display_bridge import DisplayBridge
from ...preview.compare import (COMPARE_LEAD_FRAMES, COMPARE_POOL_FRAMES,  # noqa: F401 - re-exported to tests
                               CompareController)
from ...preview.file_bridge import FileBridge, TailBridge
from ...preview.host import PreviewHost
from ...preview.inputs import inputs_of
from ...preview import decision
from ...preview.queue_pane import QueuePaneController
from ...jobs.render_job import RenderJobController
from ...preview.owner import owner_of
from ...preview.paths import resolved as _resolved_path, same_file as _same_file
from ...preview.port import PreviewHostPort
from ...preview.session import SEEK_WATCH_TIMEOUT_S as SESSION_SEEK_WATCH_TIMEOUT_S
from ...preview.source_register import ResultPicture
from ...preview.frame import FrameRef
# Phase 3b: the engine runs in SHADOW beside the page's decisions. Its events and effects are the same pure ones the
# engine's tests read; `shadow` compares them with what the page actually did and writes only to the log.
from ...preview.engine import (Cleared, DisplayAttached, FrameArrived, FrameShown, LoanAsked, LoanClosed, OwnerNamed,
                             PauseToggled, Press, Progressed, SerialMinted, Source, SourceOpened,
                             SourcePreview)
from ...preview.shadow import MismatchView, source_of
from ...preview.sink import FILE, FEED, QUEUE as QUEUE_SOURCE, TAIL
from ...preview.use_cases import present, seek, supply, transport
from ...preview.state import PreviewBackendKind
from ...constants import (
    PAUSED_STATE_SHARED_MEMORY_ID,
    FFMPEG_PATH,
    PLATFORM,
)
from ...Util import (
    log,
    log_policy,
)
# The preview package logs through its own seam (`preview/diagnostics.py`) so no preview module imports `src.Util`
# (boundary wave, 2026-12-11). The page installs the app's own log and level policy, so a preview line lands exactly
# where it landed before, under the same `RVE_LOG_DEBUG` gate.
from ...preview import diagnostics as _preview_diagnostics

_preview_diagnostics.install(sink=log, level_enabled=lambda level: log_policy().level_enabled(level))
from .SettingsTab import Settings
from ...render.render_command import build_command as build_render_command
from ...integrations.DiscordRPC import DiscordRPC
from ...models.ModelHandler import getModels
from ...render.RenderQueue import RenderOptions
from ..pages.handles import WindowHandles
from ..dialogs.queue_properties import QueuePropertiesDialog

if TYPE_CHECKING:  # pragma: no cover - annotations only; the toolkit stays a runtime import
    from ..dialogs.toolkit_dialogs import ConsoleLine

#: The read side of the backend's one crop record (`backend/rve_backend/RenderVideo.py: format_borders_line`).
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


#: The compare's two frame constants (`COMPARE_LEAD_FRAMES`, `COMPARE_POOL_FRAMES`) live with the object that reads
#: them now (`preview/compare.py`, phase 5b-5), and are re-exported here because the harness and the page's own code
#: import them from this module by name. `COMPARE_FILL_WINDOW_S` below is likewise the same number as
#: `use_cases.supply.COMPARE_FILL_WINDOW_S` (one fact, one owner: the fill's).

#: How long one source ask counts as "in flight". A span of `COMPARE_LEAD_FRAMES` costs ~40 ms of decode, so this is a
#: retry deadline, not a throttle: an ask nothing answers is re-sent on the next tick after it, which keeps a paused
#: pane's first frame arriving as quickly as the retry itself. It must stay BELOW the picture interval of a live tail
#: (~60 ms at 16 fps): at 250 ms a pending blocked two to three fills per frame, the pool fell 1-3 frames behind the
#: result and every pair timed out (measured 2026-11-26, split during inference).
COMPARE_FILL_WINDOW_S = 0.08

def queue_job_status(queue, row=None):
    """The status of the row the menu acts on (the explicit "..." row, else the first selected one), or None."""
    rows = queue.getQueue()
    if row is not None:
        try:
            index = int(row)
        except (TypeError, ValueError):
            return None
        if not 0 <= index < len(rows):
            return None
        return getattr(getattr(rows[index], "state", None), "status", "pending")
    selected = queue.selectedRows()
    if not selected:
        return None
    index = int(selected[0])
    if not 0 <= index < len(rows):
        return None
    return getattr(getattr(rows[index], "state", None), "status", "pending")


def queue_menu_entries(queue, render_state: str = "idle", row=None):
    """The queue's context-menu entries; `row` is the "..." menu's subject, None means the selection (right-click)."""
    from sli_ui_toolkit.widgets import ContextMenuAction, ContextMenuSeparator
    from ..text import i18n

    try:
        items = queue.getQueue()
    except Exception:
        items = []
    if row is not None:
        try:
            subject = [int(row)]
        except (TypeError, ValueError):
            subject = []
    else:
        subject = [int(item) for item in queue.selectedRows()]
    has_selection = bool(subject)
    # The rendering row is anchored: it can be paused or cancelled, but not removed or moved under its own pass.
    selected_statuses: list[str] = []
    try:
        selected_statuses = [
            getattr(getattr(items[index], "state", None), "status", "pending")
            for index in subject if 0 <= int(index) < len(items)
        ]
    except Exception:
        selected_statuses = []
    removable = has_selection and bool(selected_statuses) and any(s != "rendering" for s in selected_statuses)
    if not selected_statuses:
        removable = has_selection and any(0 <= int(index) < len(items) for index in subject)
    movable = has_selection and bool(selected_statuses) and all(s != "rendering" for s in selected_statuses)
    status = queue_job_status(queue, row=row)
    pausable = has_selection and status == "rendering"
    cancellable = has_selection and status in ("pending", "rendering")
    pause_label = i18n.tr("ui.queue.menu.resume" if render_state == "paused" else "ui.queue.menu.pause")
    return (
        ContextMenuAction("queue.properties", i18n.tr("ui.queue.menu.properties"), enabled=has_selection),
        ContextMenuSeparator(),
        ContextMenuAction("queue.pause", pause_label, enabled=pausable),
        ContextMenuAction("queue.cancel", i18n.tr("ui.queue.menu.cancel"), enabled=cancellable),
        ContextMenuAction("queue.requeue", i18n.tr("ui.queue.menu.requeue"),
                          enabled=has_selection and status in ("cancelled", "failed")),
        ContextMenuSeparator(),
        ContextMenuAction("queue.remove", i18n.tr("ui.queue.menu.remove"), enabled=removable),
        ContextMenuSeparator(),
        ContextMenuAction("queue.up", i18n.tr("ui.queue.menu.move_up"), enabled=movable),
        ContextMenuAction("queue.down", i18n.tr("ui.queue.menu.move_down"), enabled=movable),
    )


def queue_properties_target(queue, row=None):
    """`(job, row, row_count, selected_count)` for Properties: explicit `row` or the first selected row, else None."""
    items = queue.getQueue()
    if row is not None:
        try:
            index = int(row)
        except (TypeError, ValueError):
            return None
        if not 0 <= index < len(items):
            return None
        return items[index], index, len(items), 1
    rows = sorted({int(row) for row in queue.selectedRows() if int(row) >= 0})
    valid = [row for row in rows if row < len(items)]
    if not valid:
        return None
    index = valid[0]
    return items[index], index, len(items), len(rows)


# (line-count anchor for the ownership allowlist)
#: The overwrite dialog's own sentence: one copy, because the control verb must refuse with the text a person would
#: read, and the dialog's own code must not drift from it.
_OVERWRITE_QUESTION_TEXT = "Output files in render queue already exist, do you want to overwrite?"
OVERWRITE_QUESTION = _OVERWRITE_QUESTION_TEXT


def would_ask_for_overwrite(output_path) -> bool:
    """Would the overwrite modal appear for this output path? A pure predicate: the path and `os.path.isfile`, no widget.

    Module level and widget-free so a control verb can ask it without building the tab (`capture_server.
    start_render_job`). `askForOverwrite` asks THIS, so the two answers cannot disagree; that agreement is pinned by
    `tests/test_control_start_refusal.py`.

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

    Mirrors `ProcessTab.checkForOverwrite`, which walks EVERY row this pass will run and stops at the first refusal:
    the modal appears for the first existing output wherever it sits in the queue, so a verb that only checked
    `currentRenderOptions` could still walk into one. A row without a path cannot open a dialog and is skipped, and so
    is a row this pass will not run - `checkForOverwrite` does not ask about a done/failed/cancelled row's leftovers,
    so a verb that did would refuse a start nobody would have been asked about.
    """
    get_rows = getattr(render_queue, "getQueue", None)
    rows = get_rows() if callable(get_rows) else []
    for row in rows or ():
        if str(getattr(getattr(row, "state", None), "status", "pending") or "pending") != "pending":
            continue
        if getattr(row, "overwrite_approved", False):
            # The person already answered for this row when it was queued; no dialog would appear now.
            continue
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

    def zoom_actual_size(self, factor: float) -> None:
        """The 1:1 verb: the frame at its own pixel size, as an EXACT request rather than a wheel step.

        The pane's `set_zoom` floors at the fit scale so a wheel cannot leave gutters, and on a source SMALLER than the
        pane that floor is above 1 - the 1:1 verb then asked for 1.0, got the fit and did nothing (measured 2026-12-10:
        a 1440x1080 source in a 1570x1286 pane). `exact=True` takes the factor as stated, which is what "actual size"
        means.

        The ONE line a report of "1:1 looks wrong" needs follows the call: what was asked, what the pane answers
        afterwards, and the numbers the scale is built from. `zoom()` answers the DRAWN scale (the fit while fitted), so
        a picture that did not move reads here as `requested != applied`.
        """
        pane = self._pane()
        if pane is None:
            return
        setter = getattr(pane, "set_zoom", None)
        if not callable(setter):
            try:
                pane.reset_view()
            except Exception as exc:
                log(f"preview: 1:1 failed ({exc})")
            return
        try:
            setter(float(factor), exact=True)
        except TypeError:
            # A pane that predates `exact` (a harness double): the plain call is the closest it can answer.
            try:
                setter(float(factor))
            except Exception as exc:
                log(f"preview: 1:1 failed ({exc})")
                return
        except Exception as exc:
            log(f"preview: 1:1 failed ({exc})")
            return
        try:
            size = pane.size()
            # The PICTURE's own size and the rect it is drawn in, next to the pane: `applied` is the scale the pane
            # reports, and these are what it draws with it. A feed frame is composed at the pane's box, so its "1:1" IS
            # the fit - the two numbers below say so instead of leaving it to an argument over a screenshot.
            picture = getattr(pane, "_image_size", None)
            picture = picture() if callable(picture) else (0, 0)
            rect_reader = getattr(pane, "_frame_rect", None)
            rect = rect_reader() if callable(rect_reader) else None
            drawn = "" if rect is None else f" drawn={int(round(rect.width()))}x{int(round(rect.height()))}"
            log(f"preview: 1:1 requested={float(factor):.3f} applied={float(pane.zoom()):.3f} "
                f"fit={int(bool(pane.zoom_is_fit()))} dpr={float(pane.devicePixelRatioF()):.2f} "
                f"pane={size.width()}x{size.height()} pic={int(picture[0])}x{int(picture[1])}{drawn}")
        except Exception:
            pass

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

    The predicate itself lives in `preview.decision.queue_field_empty` (B.1/B.7): it is read from the SAME frozen
    `PreviewInputs` the user is built from, so the page's raw fields and the adapter's `queue_has_item` can no longer
    disagree about what the field holds. Telling the pane to be empty must also take away the right to paint a
    leftover picture back (`CODE_PATTERNS.md` §12) - a decoder the tab closed can still deliver a frame it emitted
    before the close.

    A LIVE RENDER is the exception (measured 2026-12-02): an empty field with a render running shows the render, so the
    feed's frames must reach the pane.
    """
    return decision.queue_field_empty(inputs_of(page))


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
    return _resolved_path(raw) or None


def _pane_is_panning(page) -> bool:
    """Whether the pane is in a pan gesture - a harness tab without a pane, or one that cannot say, answers `False`.

    Module-level like `_pane_result`: the harness tabs carry the page's FIELDS, not its methods, so a bound helper
    would answer `AttributeError` on a double that is otherwise complete.
    """
    pane = getattr(getattr(page, "page_handles", None), "proc", None)
    pane = getattr(pane, "previewLabel", None)
    running = getattr(pane, "is_panning", None)
    return bool(running()) if callable(running) else False


def _mirror_pane_panning(page) -> None:
    """Write the pane's gesture into the ONE page field `inputs_of` reads (`panning`).

    The widget's own ender belongs to `video_preview.py` (another lane); this page-side mirror is the only writer of
    the INPUT, refreshed immediately before each user decision - a frame arrival, the 100 ms tick and the want byte.
    A page double whose pane cannot say is "not panning", which is the historical answer.
    """
    setattr(page, "_pane_panning", _pane_is_panning(page))


def _end_pane_pan(page) -> None:
    """Ask the pane to end a gesture, if it has the ender (added by the `pan-half` lane); never implement it here."""
    pane = getattr(getattr(page, "page_handles", None), "proc", None)
    pane = getattr(pane, "previewLabel", None)
    ender = getattr(pane, "end_pan", None)
    if callable(ender):
        ender()


def _pane_result(page, pane, moment, image, *, source: str | None = None, index: int | None = None,
                 seq: int | None = None, gui_ms: float | None = None, decided: bool = False,
                 epoch: int | None = None, seek_answer: int | None = None,
                 origin: str | None = None, instance_id: int | None = None) -> None:
    """Hand one RESULT picture to the pane, stamped with the epoch it was PRODUCED in.

    Module-level because `_on_display_frame`/`_on_preview_frame` are also driven through minimal harness tabs
    (`types.SimpleNamespace`) that have the page's FIELDS but not its methods - exactly the shape a bound helper would
    break. The pane's `set_result` enforces the generation/moment rules; a double that predates the API gets the old
    `set_frame` call with the same numbers (it is not the shipped pane, so there is no identity to defend there).

    The one refusal made HERE is the empty queue field (`_queue_field_is_empty`): the frame gates above refuse through
    the user's kind, and this is the publication point every route passes, so a producer that outlives its user
    cannot hand the pane a picture the tab no longer shows anything for.

    `epoch` is the producing INSTANCE's stamp (wave W2). The funnel used to MINT the identity here, from the page's
    current `_result_generation`: a superseded producer's queued frame then carried the successor's number, and its
    only remaining gate - the pane's moment monotonicity - pinned the pane where the stale picture was
    (`producer-surface.md` §D, D1). A route that knows its epoch passes it; the display feed and the hand-built
    callers keep the page's number, which is what they have always meant.
    """
    if _queue_field_is_empty(page):
        return
    # 3f STEP 2 (adopted): the ENGINE decides whether this picture reaches the pane. `False` is its refusal (silent -
    # a decision, not a disagreement). A page that paints owns a presenter and `_decide_frame` raises without one
    # (wave W3b); a plain field bag has no such method, so the sink's comparison is the only gate it can have.
    generation = int(epoch) if epoch is not None else int(getattr(page, "_result_generation", 0))
    if not decided:
        # `decided=True` is the display route: the bridge ALREADY asked the engine inside `present`, and asking again
        # would judge the same picture a second time - by then the loan it answered is paid, so the second verdict is
        # a refusal and the picture would never paint.
        verdict = None
        decide = getattr(page, "_decide_frame", None)
        if callable(decide) and source is not None:
            verdict = decide(source, moment, serial=generation)
        if verdict is False:
            return
    sink = getattr(page, "_preview_sink", None) if callable(getattr(page, "_preview_sink", None)) else None
    commit = getattr(page, "_commit_result", None)
    if sink is not None and source is not None and callable(commit):
        # ONE presenter: the sink asks the policy (the user table) who may paint, refuses a non-active source,
        # holds the last picture and supplies the poster fallback. The pane call is the commit below. The picture
        # now carries its own passport: the page's epoch, the producer's publication id and content time, and - for
        # the file-backed sources - the realpath of the file it belongs to.
        # The picture's declared origin and producing instance travel with it: the funnel is a CARRIER, not a
        # second authority. Nothing here infers either from `source` - an undeclared origin stays `None` so the
        # sink applies its conservative RESULT default, and an INPUT stays INPUT when the generation has moved.
        frame = FrameRef(source=source, serial=generation,
                         seq=(seq if seq is not None else index),
                         pts=moment, index=index, path_key=_frame_path_key(page, source),
                         seek_answer=seek_answer, origin=origin, instance_id=instance_id)
        try:
            sink().present(source, frame=frame,
                         commit=lambda: commit(moment, image, generation))
        except Exception:
            pass
        _note_shown_moment(page, pane, moment, source)
        return
    setter = getattr(pane, "set_result", None)
    if callable(setter):
        setter(ResultPicture(moment=moment, picture=image, generation=generation))
        _note_shown_moment(page, pane, moment, source)
        return
    legacy = getattr(pane, "set_frame", None)
    if callable(legacy):
        legacy(image, gui_ms=gui_ms, index=index, seq=seq, media_time=moment, generation=generation)
        _note_shown_moment(page, pane, moment, source)


def _note_shown_moment(page, pane, offered, source=None) -> None:
    """THE page's picture-moment write: what the PANE accepted, not what the producer offered (wave W4b).

    The page copied `media_time` (the reader's number for a display picture, the offered pts for a decoder's) into
    `_preview_playhead` and called it "the picture's own time". When the pane REFUSED that picture - its own moment
    rule, a pair without a moment - the page's marker moved to a moment no picture stood at, and the engine, which had
    admitted the picture before the pane saw it, kept that moment as its baseline too. One picture, two baselines.

    The pane is the user (`VideoPreviewWidget._shown_time`, written only by `_accept_result`), so this function reads
    it back: the pane's shown moment when it can name one, the offer as the fallback for a double that cannot. It also
    tells the engine (`FrameShown`), because the engine's copy is DERIVED from this one.

    `source` is the producer's name: the page's `_preview_playhead` is the RENDER's position, so a QUEUE item's picture
    moves the ENGINE's baseline (a queue frame's moment is the item's own file time) and leaves the render's marker
    alone - the queue keeps its own position (`preview/queue_pane.py`). Writing it here for every source moved the
    render's marker to the item's 1 s on the tab hand-back (measured by
    `test_entering_the_queue_tab_refuses_the_render_and_leaving_repairs_the_render_file`).
    """
    moment = None
    reader = getattr(pane, "shown_moment", None)
    if callable(reader):
        try:
            moment = reader()
        except Exception:
            moment = None
    if moment is None and offered is not None:
        moment = float(offered)
    if moment is None:
        return
    if source != QUEUE_SOURCE:
        PreviewHostPort(page).set_shown_moment(float(moment), why="shown")
        page._pane_moment_known = True
    try:
        getattr(page, "_shadow_frame_shown")(float(moment))
    except AttributeError:
        pass                        # a page double with no presenter seam: there is no engine to tell
    except Exception:
        pass                        # a diagnostic beside the picture must never change the picture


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
                        color_range=None, gui_ms=None, epoch: int | None = None,
                        origin: str | None = None, instance_id: int | None = None) -> None:
    """Hand one YUV result to the pane, stamped with the epoch it was PRODUCED in (the pane shares the guards).

    `epoch` is the producing INSTANCE's stamp, exactly as `_pane_result` takes it (wave W2): the planes route was left
    without the parameter when the QImage funnel gained it, so `commit_planes(..., epoch=...)` raised
    `TypeError: _pane_result_planes() got an unexpected keyword argument 'epoch'` on the LIVE path - the offscreen
    suite never calls the plane funnel with an epoch. A route that knows its epoch passes it; the display feed and the
    hand-built callers keep the page's number.
    """
    if _queue_field_is_empty(page):
        # The playback/decoder route (planes, not QImage) passes through this helper too: the empty queue field
        # refuses it for the same reason `_pane_result` does (see there).
        return
    # 3f STEP 2 (adopted): the engine decides, exactly as in `_pane_result` (a decoder names no display generation, so
    # the seek answer is `None`). A page that paints owns a presenter; a field bag has no method and no engine.
    generation = int(epoch) if epoch is not None else int(getattr(page, "_result_generation", 0))
    verdict = None
    decide = getattr(page, "_decide_frame", None)
    if callable(decide) and source is not None:
        verdict = decide(source, pts, serial=generation)
    if verdict is False:
        return
    sink = getattr(page, "_preview_sink", None) if callable(getattr(page, "_preview_sink", None)) else None
    commit_planes = getattr(page, "_commit_result_planes", None)
    if sink is not None and source is not None and callable(commit_planes):
        # The decoder names its pictures by index; that is both the frame index and its publication id here.
        # Same declaration carrier as the QImage funnel: the declared origin and instance come from the route,
        # never from the source name, and an undeclared origin stays `None` for the sink's RESULT fence.
        frame = FrameRef(source=source, serial=generation, seq=index,
                         pts=pts, index=index, path_key=_frame_path_key(page, source),
                         origin=origin, instance_id=instance_id)
        try:
            sink().present(source, frame=frame,
                         commit=lambda: commit_planes(planes, strides, width, height, index=index,
                                                                   pts=pts, format=format, color_space=color_space,
                                                                   color_range=color_range, gui_ms=gui_ms))
        except Exception:
            pass
        _note_shown_moment(page, pane, pts, source)
        return
    setter = getattr(pane, "set_frame_planes", None)
    if not callable(setter):
        return
    try:
        setter(planes, strides, width, height, index=index, pts=pts, format=format,
               color_space=color_space, color_range=color_range, gui_ms=gui_ms,
               result_generation=generation)
    except TypeError:
        # A harness double from before the generation argument: the real pane always takes it.
        setter(planes, strides, width, height, index=index, pts=pts, format=format,
               color_space=color_space, color_range=color_range, gui_ms=gui_ms)


def _owner_table_source(tab, inputs=None, owner=None):
    """The user table's decision as a sink source name, callable on a real page OR a duck-typed harness page.

    Same reason as `_owner_of`: the frame routes are called unbound with a `SimpleNamespace` carrying only the fields
    the body reads (`test_a_finished_render_hands_the_pane_to_its_file_not_the_dead_feed` drives it that way).

    `inputs`/`owner` are the caller's ONE snapshot when it already has them (`_named_painter`), so the `rendering`
    fact is not a second `poll()` beside the one the snapshot took (A21/C5).
    """
    inputs = inputs_of(tab) if inputs is None else inputs
    owner = _owner_of(tab) if owner is None else owner
    if owner.may_paint and inputs.rendering:
        # `may_paint` is a PERMISSION, not a producer: after the job the block may still be attached and the user
        # still says the feed may paint, but the process that wrote it is gone. The snapshot's `rendering` is the ONE
        # read of that fact - the second `poll()` here was A21's defect.
        return FEED
    if owner.kind is PreviewBackendKind.DISPLAY_FEED:
        # The KIND names the feed even when the PERMISSION is withdrawn (a pan): the name must survive so the one
        # comparison can refuse the picture with the gesture's own reason instead of reporting an erased painter.
        return FEED
    return {
        PreviewBackendKind.LIVE_TAIL: TAIL,
        PreviewBackendKind.FINISHED_FILE: FILE,
        PreviewBackendKind.QUEUE_FILE: QUEUE_SOURCE,
    }.get(owner.kind)


def _named_painter(page, inputs, owner) -> str | None:
    """The painter's NAME from the ONE snapshot: the engine's source once it has spoken, else the user table's.

    Module-level because the frame routes and `_active_picture_source` are also driven unbound on duck-typed tabs
    (`tests/preview/test_preview_facts.py`), which carry the page's fields but not its methods.

    No permission is ANDed in here any more (A23/B.7): `may_paint` is the DISPLAY FEED's permission and the gesture
    that stands it down is an INPUT of `preview.decision.may_paint`, so erasing the name here made the sink report a
    second refusal it could not name. The name is what the page decided; whether THIS picture may paint is the one
    comparison's answer.
    """
    shadow = getattr(page, "_shadow", None)
    if shadow is not None:
        try:
            source = shadow.state.source
        except Exception:
            source = None
        if source is not None and getattr(source, "value", "none") not in (None, "none"):
            return str(source.value)
    return _owner_table_source(page, inputs, owner)


def _owner_of(tab):
    """The one snapshot -> decision path, callable on a real page OR a harness double bound to these methods.

    Frame handlers are called unbound with a duck-typed tab in the harness, so the shared path lives here rather than
    only on the class; `ProcessTab._owner` is the page-side name for the same read.
    """
    return owner_of(inputs_of(tab))


#: "Fill this field from the sink after the page acted" for `_shadow_view`. An explicit `None` means the page did
#: not report the field at all, which the shadow must skip (no speculation).
_SHADOW_AUTO = object()


def _bridge_for(page) -> DisplayBridge:
    """The page's display bridge, or a host-backed one over a hand-wired harness tab's plain fields.

    Frame handlers are also invoked unbound on `SimpleNamespace` tabs that carry the page's FIELDS but not its
    methods; such a tab has no bridge, and the rules read/write its own fields instead. A real page always owns a
    bridge (created lazily here for a `object.__new__` double in the harness).
    """
    bridge = getattr(page, "_display_bridge", None)
    if bridge is None:
        bridge = DisplayBridge(page, host_backed=True)
    return bridge


def _follower_for(page, which: str):
    """The page's tail/file bridge, or a host-backed one over a hand-built harness tab's plain fields.

    The frame slots are also invoked unbound on `SimpleNamespace` tabs that carry the page's FIELDS but not its
    methods; such a tab has no bridge, so the follower reads/writes its own fields instead (the display bridge's
    `host_backed` seam). A real page always owns both followers, constructed in `__init__`.
    """
    bridge = getattr(page, f"_{which}_bridge", None)
    if bridge is None:
        cls = TailBridge if which == "tail" else FileBridge
        bridge = cls(page, host_backed=True)
    return bridge


def _bridge_field(name: str, which: str | None = None):
    """A page property that reads/writes a bridge's field, so the old raw names keep their one owner."""
    def target(self):
        return _bridge_for(self) if which is None else _follower_for(self, which)

    def getter(self):
        return getattr(target(self), name, None)

    def setter(self, value):
        setattr(target(self), name, value)

    return property(getter, setter)


def _job_field(name: str):
    """A page property that reads/writes the render job's field, so the old raw names keep their one owner.

    Same seam as `_bridge_field`, with the controller created lazily on the page (`_ensure_job`), so a tab built with
    `object.__new__` by the harness - which never ran `__init__` - still reads and writes ONE field, not a copy.
    """
    def getter(self):
        return getattr(self._ensure_job(), name, None)

    def setter(self, value):
        setattr(self._ensure_job(), name, value)

    return property(getter, setter)


def _compare_field(name: str):
    """A page property that reads/writes the compare controller's field, so the old raw names keep their one owner.

    Same seam as `_job_field`, with the controller created lazily on the page (`_ensure_compare`). The register, the
    decoder, the ask's record, the fill's budget and the press ticket are the controller's facts now (phase 5b-5);
    the use cases and the harness that reach them by their old names write the SAME field, never a page copy.
    """
    def getter(self):
        return getattr(self._ensure_compare(), name, None)

    def setter(self, value):
        setattr(self._ensure_compare(), name, value)

    return property(getter, setter)


def _sync_publication(page, pane, moment, picture, *, index=None) -> bool:
    """Present ONE display publication's source half through the page's compare owner (plan P4b).

    The commit path is also driven unbound on tabs that carry the page's fields but no methods (see
    `_display_commit`), and such a tab has no owner to ask: the ONE rule is then called directly
    (`present.paint_publication_pair` - the same function the controller's `sync()` calls), never a second copy of it.
    """
    controller_for = getattr(page, "_ensure_compare", None)
    controller = controller_for() if callable(controller_for) else getattr(page, "_compare", None)
    sync = getattr(controller, "sync", None)
    if callable(sync):
        return bool(sync(publication=(pane, moment, picture, index)))
    return bool(present.paint_publication_pair(page, pane, moment, picture, index=index))


def _display_commit(page, source: str, moment, image) -> None:
    """Paint one admitted display picture and do the page's own work around it (the bridge calls this via `commit`).

    Module-level for the same reason as `_pane_result`: frame slots are driven unbound on tabs that carry the page's
    FIELDS but not its methods. Everything here is the host's - the pane, the compare, the press and the shadow - so
    it stays on this side of the bridge. Only the admission gates live in `display_bridge.present`.
    """
    pane = getattr(getattr(getattr(page, "page_handles", None), "proc", None), "previewLabel", None)
    bridge = _bridge_for(page)
    if hasattr(pane, "set_frame"):
        # Only the seek's clock is closed here: the FRAME itself is counted by the pane (`set_frame`), because this
        # function and the panel would otherwise count the same picture twice (measured 2026-11-24: `frames=2`
        # for one frame on screen).
        pressed_at = getattr(page, "_seek_pressed_at", None)
        # The display channel's own sequence is the identity of a composited picture: the renderer's frame counter
        # is a different fact (it is what the log used to print, and it named frames the pane was not showing).
        # The feed read that identity when it accepted this picture, so a repaint cannot pair a picture with the
        # counter of the one that replaced it.
        named = bridge.shown()
        seq = named[1] if named else None
        media_time = bridge.shown_time()
        _pane_result(page, pane, media_time, image, source=FEED, seq=seq, decided=True,
                     seek_answer=bridge.picture_seek_answer())
        # ONE publication, two halves (plan P4b): when the renderer sent the input frame it composited, this
        # picture's source half comes from THAT picture - no register lookup, no second decode, no asking the
        # source decoder for a moment the renderer has just handed over. The presentation rules (the pane's own
        # moment, a GAP instead of a neighbour, nothing at all while the poster is up) are `present`'s, and a
        # publication without an original (a forced seek frame, an old writer) falls through to today's path.
        feed = getattr(page, "_feed", None)
        source_picture, source_index = _publication_pair(feed)
        paired = False
        if source_picture is not None:
            try:
                paired = _sync_publication(page, pane, media_time, source_picture, index=source_index)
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
                page._source_fill(float(media_time))
            except Exception:
                pass
        # The picture's own time IS the pane's position - and the pane is the one that knows it (W4b): the moment is
        # read back from the pane by `_note_shown_moment` inside the publication funnel, so a picture the pane refused
        # cannot move the marker. Without the write at all the feed's pane left the position at 0.0 and Play started
        # the file at its beginning instead of where the render stood (measured 2026-11-25: an export at 21 % and a
        # Play that replayed from 0.000 s), so the funnel's write is load-bearing.
        # The pair paints together: the source for this moment is already in the pool, so it is handed over in the
        # same repaint instead of letting the source's own arrival repaint the picture a moment later - which is
        # the "one drawn, then the other" the user sees (2026-11-26). A publication that carried its own original
        # has already painted both halves above; re-presenting the moment from the register there would replace
        # the publication's picture with a second decode of the same moment (or blank it with a gap).
        if not paired:
            paint_pair = getattr(page, "_source_paint_pair", None)
            if callable(paint_pair):
                paint_pair()
        # A picture with NO media time is a streaming frame, not this press's answer; opening this
        # block to it closed the wrong seek (test_display_wiring, 2026-12-01). Keep the original gate.
        pending = bool(bridge._field("_display_seek_pending", False))
        if pressed_at is not None and pending and media_time is not None:
            # Close the seek here, and only here: the gate above already refused every picture that does not
            # answer the request, so this publication IS the answer. The log names both generations as well as the
            # two times, because a press -> answer turnaround is only a cost when the picture is the right one.
            shown = getattr(pane, "shown", None)
            shown_time = getattr(pane, "shown_time", None)
            fields = dict(target=getattr(page, "_seek_target_frame", None),
                          landed=shown() if callable(shown) else None,
                          target_s=getattr(page, "_seek_target_s", None),
                          landed_time=shown_time() if callable(shown_time) else None,
                          target_gen=getattr(page, "_seek_generation", None),
                          landed_gen=bridge.picture_seek_answer())
            turnaround_ms = (time.perf_counter() - pressed_at) * 1000.0
            # The display route's own settlement (E1, 2026-12-01): `settled()` writes the legacy
            # ts-before-target_gen shape that seek_profile cannot join; `settle_display_answer`
            # emits ONE parser-friendly close line and fails closed when the picture is not the
            # press's answer. Decoder/tail/queue routes do not pass through this handler.
            closed = seek.settle_display_answer(
                page,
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
                    return
                ticket = getattr(page, "_press", None)
                if ticket is not None and ticket.open:
                    ticket.settled(landed=fields["landed"], landed_time=fields["landed_time"],
                                   turnaround_ms=turnaround_ms, landed_gen=fields["landed_gen"])
                else:
                    telemetry.note_seek(turnaround_ms, **fields)
            # Both closes go through their one owner, each with a reason: the press clock through seek's closer,
            # the generation through the ask's writer. This used to be a third direct close of both facts.
            seek.close_press(page, why="display-commit")
            seek.set_display_ask(page, pending=None, generation=None, why="display-commit")
        if media_time is not None:
            # The painter reports the picture to the pane's press session (plan P2), AFTER this slot's own settle
            # block has run: the press telemetry keeps its order and its one line per press, and the session then
            # records the picture that stands (or answers) as the pane's position. A display picture's identity is
            # the channel's `seq`, not a frame index, so no index is claimed here; the producers that number
            # frames report theirs in `_on_preview_frame`.
            from ...preview.session import Painted

            session_of = getattr(page, "_press_session", None)
            if callable(session_of):
                session_of().observe(Painted(media_time=media_time))
        if hasattr(pane, "set_progress"):
            pane.set_progress(
                rendered=page.currentFrame,
                total=page.max_value,
                playhead=page._result_playhead(),
                duration=page._clip_duration(),
            )
    else:
        # A pane from before `set_frame` (the raster `ImageLabel`, a harness double): paint the SAME picture as a
        # pixmap. This branch used to read `frame.*` - a name that does not exist in this scope, so it raised instead
        # of painting (pyflakes named it; the app had no undefined-name gate until 2026-12-11).
        if image is None:
            return
        pixmap = QtGui.QPixmap.fromImage(image)
        pane.setPixmap(page.getRoundedPixmap(pixmap, corner_radius=10))


def _note_stream_refusal(page, bridge) -> None:
    """Log the streaming picture a pending press REFUSED, once per press, when it has a ticket to write to."""
    ticket = getattr(page, "_press", None)
    if ticket is None or not ticket.open:
        return
    named = bridge.shown()
    ticket.note_stream(seq=named[1] if named else None,
                       media_time=bridge.shown_time(),
                       landed_gen=bridge.picture_seek_answer())


#: The one word the run card must never state (measured 2026-12-04). The card's numbers have their placeholders before a job; a PHASE word over them claims something
#: is happening. Kept as a module constant because the harness and the job's freeze both read it.
IDLE_STATE_WORD = "Idle"


def run_card_state_word(status) -> str:
    """The phase word the run card MAY state: everything except the idle word, which is no phase at all.

    The card is the transport's plate, on screen from the first paint, so "Idle" was a claim about a job that does not
    exist. Empty is the honest answer: the plate still shows `frame 0 / —`, `0% · — left`, `— fps`, `0:00:00 elapsed`.
    A finished job keeps its frozen numbers but not this word either (measured 2026-12-04); `Failed` and the live phases pass through untouched.
    """
    text = str(status or "").strip()
    return "" if text.casefold() == IDLE_STATE_WORD.casefold() else text


def queue_menu_row_widget(widget, row):
    """The row widget at `row` for a `RenderQueueTable` (the tab's or the card's), or None."""
    for name in ("row_at", "row_widget"):
        resolver = getattr(widget, name, None)
        if not callable(resolver) or row is None:
            continue
        try:
            found = resolver(int(row))
        except Exception:
            found = None
        if found is not None:
            return found
    return None


def arm_queue_menu_press_guard(tab) -> None:
    """Install (or re-install) the press guard as the application's newest event filter, once per menu."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return
    previous = getattr(tab, "_queue_menu_press_guard", None)
    if previous is not None:
        try:
            app.removeEventFilter(previous)
        except Exception:
            pass
    guard = _QueueMenuPressGuard(tab)
    app.installEventFilter(guard)
    tab._queue_menu_press_guard = guard


def queue_menu_owns_press(tab, global_pos) -> bool:
    """Whether this press landed on the "..." of the row whose menu is open right now.

    The menu is up (the guard is only consulted while it is), so the only press that may CLOSE it is the one on
    its own opener. A press on the row's title, another row, or the pane is an ordinary outside press and keeps
    the toolkit's dismissal, which is already the correct behaviour.
    """
    opened = getattr(tab, "_queue_menu", None)
    try:
        if opened is None or not opened.isVisible():
            return False
    except RuntimeError:              # the surface was destroyed with its hide
        return False
    row = getattr(tab, "_queue_menu_row_widget", None)
    if row is None:
        return False
    try:
        from ..widgets.queue_table import QUEUE_REGION_MENU
    except Exception:                 # pragma: no cover - a tree without the row module
        return False
    try:
        rect = QRectF(row.region_rect(QUEUE_REGION_MENU))
        local = row.mapFromGlobal(QPoint(int(global_pos.x()), int(global_pos.y())))
        return rect.contains(QPointF(float(local.x()), float(local.y())))
    except Exception:
        # A row double without the region map: its whole rect is the opener. A press on the title then closes the
        # menu and arms the marker - and the release there produces no menu request, so the marker is cleared by
        # the next press instead of swallowing a later open.
        try:
            return QRect(row.mapToGlobal(QPoint(0, 0)), row.size()).contains(global_pos)
        except Exception:
            return False

def queue_menu_press_event(tab, event) -> bool:
    """One application event, filtered for the queue menu's own opener (see `_QueueMenuPressGuard`).

    Never consumes the event: the press must still reach the row (selection, ripple) and the toolkit's flyout
    manager. It only states that this gesture's menu request must not open a second menu.
    """
    if event.type() != QEvent.Type.MouseButtonPress:
        return False
    try:
        if event.button() != Qt.MouseButton.LeftButton:
            return False
        point = event.globalPosition().toPoint()
    except Exception:                 # pragma: no cover - a non-mouse event with a press type
        return False
    # ONE PHYSICAL PRESS CAN BE DELIVERED MORE THAN ONCE: the row view forwards the press it received to the row that
    # hit-tests it, so this filter sees the same event twice (measured 2026-12-07: both deliveries carried timestamp 502
    # while every real click of the user carries a new one). The second copy arrives with the menu already closed -
    # treating it as a new gesture cleared the marker, and the release rebuilt the menu the press had just closed, which
    # is the kebab that "cannot close its own menu" again. Same stamp means same gesture.
    stamp = int(getattr(event, "timestamp", lambda: 0)())
    same_gesture = stamp and stamp == getattr(tab, "_queue_menu_press_stamp", None)
    tab._queue_menu_press_stamp = stamp
    if not queue_menu_owns_press(tab, point):
        if not same_gesture:
            # A press ANYWHERE ELSE is a new gesture: whatever a previous one left behind cannot answer for it.
            tab._queue_menu_toggle_press = False
        return False
    tab._queue_menu_toggle_press = True
    opened = getattr(tab, "_queue_menu", None)
    if opened is not None:
        try:
            opened.close()
        except RuntimeError:          # pragma: no cover - already gone
            pass
    return False


class _QueueMenuPressGuard(QObject):
    """The press that dismisses the queue menu never re-opens it (measured 2026-12-04).

    The queue menu is an in-window surface, so a press on the row's "..." reaches the button while the menu is up -
    and the toolkit closes the menu on that press (an outside press dismisses a flyout) BEFORE the row's release
    handler runs. The handler then found "no menu open" and built a fresh one, which is the user's "the kebab cannot
    close its own menu, it spawns a new one".

    The decision cannot wait for the release: by then the toolkit has already hidden the menu and `isVisible()` can no
    longer tell "this menu's own opener" from "any press". So the press is read first - this filter is re-installed on
    every open, which makes it the most recently installed application filter and therefore the first one Qt calls -
    and it records ONE fact on the tab (`_queue_menu_toggle_press`): the press landed on the open menu's own opener.
    The tab closes the menu itself (idempotent with the toolkit's dismiss) and the release's `show_menu` request is
    consumed instead of building a second menu.

    A new press clears the marker first, so a gesture that ends away from the kebab cannot swallow a later open: the
    marker is only ever read by the request that this very press produces.
    """

    def __init__(self, tab) -> None:
        super().__init__(None)
        try:
            self._tab = weakref.ref(tab)
        except TypeError:              # pragma: no cover - a double that cannot be weakly referenced
            self._tab = lambda: tab

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt API
        tab = self._tab()
        if tab is None:
            return False
        try:
            return bool(queue_menu_press_event(tab, event))
        except Exception:              # the tab went away mid-gesture: nothing to guard any more
            return False


class _ConsoleThemeRelay(QObject):
    """Re-resolve the buffered log lines' colours when the palette moves, and die with the console.

    `ProcessTab` is a plain object, so a bound method connected straight to the process-wide `theme_changed` would
    outlive the C++ console it repaints: a later switch would call `set_lines` on a deleted widget. A small QObject
    PARENTED to the console gets Qt's automatic disconnect - the same shape the compare's frame relay and the General page's
    `_ThemeRepaintRelay` use for their page-owned listeners.
    """

    def __init__(self, page: "ProcessTab", console) -> None:
        super().__init__(console)
        self._page = page

    def refresh(self, *_args) -> None:
        self._page._recolour_console()


def _pass_failed_here(page) -> bool:
    """Whether the LAST pass failed ON THE FILE THE PANE SHOWS - a failure of another item is not this pane's.

    The record (`_pass_failed`) outlives the pass until the next start, so without this a failed job would keep the
    plate over every item the person selects afterwards. `currentRenderOptions` still names the failed job's input
    after the process is gone (`render_job` keeps it on purpose), which is the file to compare.
    """
    if not _pass_failed(page):
        return False
    failed_input = str(getattr(getattr(page, "currentRenderOptions", None), "inputFile", "") or "")
    shown = str(getattr(page, "_queue_pane_input", "") or "")
    if not failed_input or not shown:
        return False
    same = _same_file(shown, failed_input) or shown == failed_input
    if not same:
        return False
    # THE ROW OVERRIDES THE RECORD: "Put back to work" moves a failed row to `pending`, and the person has said it
    # is to be processed again - the previous failure is then history, not this pane's state (measured 2026-12-12:
    # the requeued row read `pending` in the list while the plate kept the failed sentence). A PREVIEW has no row
    # (`-`), so its own failure keeps applying.
    return _row_status(page) in ("-", "failed", "cancelled")


def _row_status(page) -> str:
    """The status word of the queue row this pane belongs to (`-` when the pane is not a queue item).

    A STOPPED job is a row word, not a pane word: `cancelled` and `failed` are what the transport's cross and a
    crashed pass leave behind, while the page's own `_render_state` returns to `idle` for both. The video-state
    line names the row so "cancelled" and "finished" do not read as one state.
    """
    source = str(getattr(getattr(page, "currentRenderOptions", None), "inputFile", "") or "")
    if not source:
        source = str(getattr(page, "_queue_pane_input", "") or "")
    if not source:
        return "-"
    model = _queue_model(page)
    # The store's index answers by resolved path with ONE resolution: this reader runs on the 100 ms GUI tick,
    # once per state line, and resolving every row's path per call saturated that thread over NTFS-FUSE inputs
    # (measured 2026-12-13: every stack sample of the frozen window sat here). A model without the index - a
    # test double - keeps the linear scan below, which is its only shape.
    finder = getattr(model, "row_for_input", None)
    if callable(finder):
        try:
            row = finder(source)
        except Exception:
            return "-"
        if row is None:
            return "-"
        word = str(getattr(getattr(row, "state", None), "status", "") or "")
        return word or "-"
    target = _resolved_path(source) or source
    try:
        rows = model.getQueue()
    except Exception:
        return "-"
    for row in rows:
        path = str(getattr(row, "inputFile", "") or "")
        if not path:
            continue
        same = (_resolved_path(path) == target) or path == source
        if same:
            word = str(getattr(getattr(row, "state", None), "status", "") or "")
            return word or "-"
    return "-"


def _queue_model(page):
    """The render queue the page belongs to: the WINDOW's (`ProcessTab.parent.renderQueue`), never a page field.

    Measured 2026-12-12: `self.renderQueue` does not exist on the page, and the two readers that used it caught the
    `AttributeError` and answered "no row" - so `_queue_pane_failed` was False for every item (the plate never said
    "failed") and "Put back to work" moved the row while the previewer saw nothing change.
    """
    return getattr(getattr(page, "parent", None), "renderQueue", None)


def _pass_failed(page) -> bool:
    """Whether the LAST pass ended in failure: the job controller's own record, one writer (`render_job`).

    Not the row's status: a preview has no row at all, and a killed export's row carries the app's classification
    (`mark_finished(ok=…)`), which answers a different question than "the process died". The list is cleared at every
    start, so a new pass is clean; a missing record (a hand-built page) is "no failure" and keeps the old answer.
    """
    try:
        return bool(getattr(page, "_render_failures", None) or ())
    except Exception:
        return False


class ProcessTab:
    #: Kept here as well so the page's tick and the harness read the same constant the bridge renews with.
    START_LOAN_RETRY_S = DisplayBridge.START_LOAN_RETRY_S

    # -- the bridge seam -----------------------------------------------------------------------------
    # The eleven fields below belong to `DisplayBridge`; these properties are the only way the page (and the
    # `inputs_of`/`owner_of` readers that keep their old names) reach them. `object.__new__` doubles in the harness
    # get a bridge lazily, so assigning one of these fields before `__init__` still works.
    @property
    def _display_bridge(self):
        bridge = self.__dict__.get("_bridge")
        if bridge is None:
            bridge = self.__dict__["_bridge"] = DisplayBridge(self)
        return bridge

    @_display_bridge.setter
    def _display_bridge(self, bridge) -> None:
        self.__dict__["_bridge"] = bridge

    _display = _bridge_field("_display")
    _feed = _bridge_field("_feed")
    _display_box = _bridge_field("_display_box")
    _display_box_writer = _bridge_field("_display_box_writer")
    _announced_box = _bridge_field("_announced_box")
    _display_seek_pending = _bridge_field("_display_seek_pending")
    _seek_generation = _bridge_field("_seek_generation")
    _display_loan_fraction = _bridge_field("_display_loan_fraction")
    _display_loan_at = _bridge_field("_display_loan_at")
    _display_loan_retried = _bridge_field("_display_loan_retried")
    _display_loan_paid = _bridge_field("_display_loan_paid")
    _display_loan_asks = _bridge_field("_display_loan_asks")

    # -- the tail/file seam: the page reaches the followers' fields through these names (phase 5b-3) ----
    # `_follower_for` gives an `object.__new__` double a lazy bridge, so assigning one of these fields before
    # `__init__` still lands in the user of the fact.

    @property
    def _tail_bridge(self):
        bridge = self.__dict__.get("_tail_bridge_obj")
        if bridge is None:
            bridge = self.__dict__["_tail_bridge_obj"] = TailBridge(self)
        return bridge

    @_tail_bridge.setter
    def _tail_bridge(self, bridge) -> None:
        self.__dict__["_tail_bridge_obj"] = bridge

    @property
    def _file_bridge(self):
        bridge = self.__dict__.get("_file_bridge_obj")
        if bridge is None:
            bridge = self.__dict__["_file_bridge_obj"] = FileBridge(self)
        return bridge

    @_file_bridge.setter
    def _file_bridge(self, bridge) -> None:
        self.__dict__["_file_bridge_obj"] = bridge

    _live_tail = _bridge_field("_live_tail", "tail")
    _live_tail_path = _bridge_field("_live_tail_path", "tail")
    _live_tail_wanted = _bridge_field("_live_tail_wanted", "tail")
    _tail_origin_logged = _bridge_field("_tail_origin_logged", "tail")
    _preview_decoder = _bridge_field("_preview_decoder", "file")
    _preview_playback_path = _bridge_field("_preview_playback_path", "file")
    _preview_duration = _bridge_field("_preview_duration", "file")

    # -- the host accessors the bridges call ---------------------------------------------------------

    def pane(self):
        """The painted widget - the bridge never constructs or imports a widget."""
        return getattr(getattr(getattr(self, "page_handles", None), "proc", None), "previewLabel", None)

    def commit_planes(self, frame, source: str, gui_ms: float, *, pane=None, planes_frame=None, epoch=None) -> None:
        """The one painter for an admitted tail/file frame: planes go to the shader, RGB becomes a QImage.

        The follower owns the moment, the playhead and the pair; the page owns the pane API, its generation and
        the sink's commit. Both paths go through the same module-level helpers every other result producer uses.
        """
        from PySide6.QtGui import QImage as _QImage

        if pane is None:
            pane = self.pane()
        if planes_frame is None:
            planes_frame = str(getattr(frame, "format", "") or "") in ("yuv420p10le", "yuv420p")
        if not (hasattr(pane, "set_frame") or hasattr(pane, "set_result")):
            return
        if planes_frame and hasattr(pane, "set_frame_planes"):
            _pane_result_planes(
                self, pane, frame.planes, frame.strides, frame.width, frame.height,
                source=source, index=getattr(frame, "index", None), pts=getattr(frame, "pts", None),
                format=str(getattr(frame, "format", "") or ""),
                color_space=getattr(frame, "color_space", None),
                color_range=getattr(frame, "color_range", None), gui_ms=gui_ms, epoch=epoch)
        else:
            image = _QImage(bytes(frame.buffer), frame.width, frame.height, frame.stride,
                            _QImage.Format.Format_RGB888).copy()
            _pane_result(self, pane, getattr(frame, "pts", None), image,
                         source=source, index=getattr(frame, "index", None), gui_ms=gui_ms, epoch=epoch)

    def commit(self, source: str, moment, image) -> None:
        """The one painter's whole path: result, pair, seek settlement, press session and strip progress."""
        return _display_commit(self, source, moment, image)

    def paused(self) -> bool:
        """Whether the transport holds a frame (the bridge only reads this). Logic: `PreviewHost.paused`."""
        return self._ensure_host().paused()

    def generation(self) -> int:
        """The result generation both pictures must belong to - the job's token, read, never minted by a reader."""
        return int(getattr(self, "_result_generation", 0) or 0)

    def sink_source(self):
        """The producer of the picture the sink last committed, or None when no presenter has run yet.

        The sink is the only writer of "what is on the pane", so this is the one honest answer to "is the picture a
        frame whose original exists, or the POSTER fallback" (the compare's poster rule reads it). Logic:
        `PreviewHost.sink_source`.
        """
        return self._ensure_host().sink_source()

    def pane_visible(self) -> bool:
        """Whether somebody is there to see the picture - the one widget read the user may not carry.

        A pane that goes away cannot keep a gesture armed: the first hidden answer ends it through the pane's own
        ender (if the pane has one). The transition guard keeps that to one call per hide.
        """
        visible = self._display_pane_shown()
        if not visible and bool(getattr(self, "_pane_was_visible", True)):
            self._end_pan()
        self._pane_was_visible = visible
        return visible

    # -- the presenter's state (phase 5b-6): `PreviewHost` owns it, these names are the delegators ---------

    def _ensure_host(self) -> PreviewHost:
        """The presenter's ONE state, built in `__init__` - or seeded from a hand-built page's own fields.

        A harness page (`object.__new__(ProcessTab)`) carries the page's FIELDS and none of its construction, and it
        sets them by the old names (`tab._preview_paused`, `tab._sink`, `tab._shadow`). The host is therefore created
        on first use and ADOPTS what those fields held, so a double keeps answering exactly what it carried while the
        shipped page has one owner from its first line. The popped keys are the same names the properties below read
        when there is no host yet.
        """
        host = self.__dict__.get("_host")
        if host is None:
            host = PreviewHost(
                self,
                paused=bool(self.__dict__.pop("_preview_paused", True)),
                sink=self.__dict__.pop("_sink", None),
                shadow=self.__dict__.pop("_shadow", None),
            )
            self.__dict__["_host"] = host
        return host

    @property
    def _preview_paused(self) -> bool:
        """The transport hold: `PreviewHost`'s field, reached by the name every reader already uses.

        A read-only fact with one writer (`PreviewHost.set_paused` / `set_held`); the property exists because the
        bridges, `inputs_of` and the seek use case read `_preview_paused` by name and because a hand-built harness page
        stores it by that name before it has a host. Assigning it delegates to the host's state-only write.
        """
        host = self.__dict__.get("_host")
        if host is not None:
            return bool(host.paused())
        return bool(self.__dict__.get("_preview_paused", True))

    @_preview_paused.setter
    def _preview_paused(self, paused: bool) -> None:
        host = self.__dict__.get("_host")
        if host is not None:
            host.set_held(bool(paused))
            return
        self.__dict__["_preview_paused"] = bool(paused)

    @property
    def _sink(self):
        """The pane's ONE presenter: `PreviewHost`'s field, under the name the page and its callers read."""
        host = self.__dict__.get("_host")
        if host is not None:
            return host.present_sink()
        return self.__dict__.get("_sink")

    @_sink.setter
    def _sink(self, sink) -> None:
        host = self.__dict__.get("_host")
        if host is not None:
            host.set_sink(sink)
            return
        self.__dict__["_sink"] = sink

    @property
    def _shadow(self):
        """The engine in SHADOW: `PreviewHost`'s field, under the name the page and its callers read."""
        host = self.__dict__.get("_host")
        if host is not None:
            return host.shadow()
        return self.__dict__.get("_shadow")

    @_shadow.setter
    def _shadow(self, engine) -> None:
        host = self.__dict__.get("_host")
        if host is not None:
            host.set_shadow(engine)
            return
        self.__dict__["_shadow"] = engine

    @_shadow.deleter
    def _shadow(self) -> None:
        """Drop the engine. The page then cannot decide a frame (`NoPresenter`), so this is a deliberate diagnostic
        state, not a painting one; wave W3b removed the "fall back to the older gates" answer."""
        host = self.__dict__.get("_host")
        if host is not None:
            host.set_shadow(None)
            return
        self.__dict__.pop("_shadow", None)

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
        #: The once-a-second status row is the JOB's clock (`LiveStatus`, moved to `preview/render_job.py` in phase
        #: 5b-4); the entry the tick appends is remembered here, so the next second REPLACES it instead of stacking
        #: another one (a 30-minute render leaves one row, not 1800).
        self._log_status_entry: LogLine | None = None
        #: The GPU the backend named (`Using Device: ...`), read from the stream for the engine-build estimate's slot.
        self._gpu_name = ""
        #: The recorded build durations (`<state>/engine-build-times.json`, legacy root read on fallback), loaded on
        #: the first build line and kept for the process; `None` until then.
        self._build_history: BuildHistory | None = None
        self.isOverwrite = False
        self.outputVideoHeight = None
        self.outputVideoWidth = None
        self.currentFrame = 0
        self.fps = 0
        #: The slot's fps BEFORE rounding: THE number the run card, the log line and the queue row state (defect 3,
        #: 2026-12-08). The backend measures it where a frame is finished (`RenderVideo._status_snapshot`) and writes
        #: it to the render-status block; this field is the app's copy of that one value, and the tick publishes it
        #: into the queue's `JobState.fps` (`update_progress(fps=...)`) instead of letting any surface recompute it.
        self.fps_value = 0.0
        #: The core's remaining time in seconds, beside `fps_value` for the same reason. `self.eta` is its formatted
        #: spelling for the widgets; this is the number the schedule reads.
        self.eta_seconds: float | None = None
        self.eta = 0
        self.max_value = 0
        #: The reuse gate's counters, read from the render-status record and stated by the once-a-second log line.
        #: `processed` is how many frames the gate judged (the denominator), `reused` how many it served from the
        #: cached result. Both reset with the card, so a new job never opens on the previous run's figure.
        self.reused_frames = 0
        self.processed_frames = 0
        self.isPreview = False
        self.userKilled = False
        #: The PASS latches the transport sets (measured 2026-12-09): `_pass_paused` holds the QUEUE between jobs,
        #: `_pass_cancelled` stops the pass after the job in flight. The backend's own pause flag only stops the job
        #: that is running; without these, a pause did not hold the queue and a kill let the next row start.
        self._pass_paused = False
        self._pass_cancelled = False
        #: The queue row the live job came from belongs to the job controller now (`currentRenderOptions`, phase
        #: 5b-4), together with its process, its return codes and its generation; the page reads them through the
        #: properties below.
        self.status = ""
        #: The run card's repaint gate (`_run_card_state`) and the FINISHED job's frozen snapshot (`_run_card_final`)
        #: are the job controller's fields now; their comments moved with them, into `preview/render_job.py`. The page
        #: reaches them through the properties below, and `_update_run_card` stays the card's one painter.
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
        #: The live preview's file, its pending request and the built loop now belong to `TailBridge`; the finished
        #: file's decoder, path and duration to `FileBridge` (phase 5b-3). The page reaches them through the field
        #: properties above. The request is made from the render's worker thread, which has no Qt event loop
        #: (see `TailBridge.start`), and the loop is built on the pane's GUI tick (`TailBridge.ensure`).
        #: A preview does not run away by itself: it stands paused on a frame until the transport is pressed (owner,
        #: 2026-11-23: "добавь паузу и чтобы изначально на ней и стояло"). One flag for both owners of the pane, and
        #: its owner is the presenter's state object (phase 5b-6): `PreviewHost` holds the hold, the sink and the
        #: shadow, and this page reaches them through the accessors below. `PreviewHost.set_paused` is the ONE writer.
        self._host = PreviewHost(self)
        #: The control surface's one source of truth (`src/preview/`): the page feeds it facts, the bars render it.
        #: Built in `_install_preview_controls` (QConnect) once the page's widgets exist; `None` on a page without a
        #: preview surface (the raster fallback or a stub in a test).
        self._preview_controller = None
        self._preview_controls = None
        self._preview_surface = None
        self._preview_zoom = 1.0
        self._preview_zoom_fit = True
        #: The box the picture is composed in follows this flag: `True` = fitted (the pane's device box), `False` = a
        #: zoom (the file's own pixels). Kept apart from `_preview_zoom_fit` so a state tick cannot fake a transition.
        self._pane_box_fit_applied = True
        #: The media time of the last frame the pane was given, so a paused hand-over to the finished file stands
        #: where the picture already is instead of jumping to 0.
        self._preview_playhead = 0.0
        #: Whether the pane has a MOMENT at all - not whether that moment is past zero. A render that just started
        #: stands on frame 0, and treating that as "no moment yet" made the hand-back seek to the produced edge when a
        #: person left the queue tab (measured 2026-12-09: `playhead 0.000s -> 4.963s` on the switch out).
        self._pane_moment_known = False
        #: The queue pane's controller: one object holds the selected file's path, the playhead
        #: remembered per path, the one decoder that serves the tab and the "nothing to compare" marker. The page
        #: keeps a thin `self._queue` and the old `_queue_*` names as delegators; the controller owns the fields.
        self._queue = QueuePaneController(self)
        #: The index of the Render Queue page in `processSettingsContainer`, resolved by identity in `QConnect`.
        self._queue_tab_index: int | None = None
        #: The export pane's display channel: ONE object now owns the block the GUI allocates before the backend
        #: starts (`video.channel.DisplayReader`), the chain over it (`video.feed.PreviewFeed`), the announced box,
        #: the pending seek and the one-frame loan. The page reaches those facts through the bridge properties above;
        #: the reader's attachment stays its own fact and is one of the raw inputs `preview.owner.owner_of` reads -
        #: the ONE answer to "who paints, who may ask for a frame, how far may a press reach" (plan P2).
        self._display_bridge = DisplayBridge(self)
        #: The two file followers: the live tail and the finished-file playback own their decoders, paths and
        #: clocks (phase 5b-3). They call back into this page through the host accessors above.
        self._tail_bridge = TailBridge(self)
        self._file_bridge = FileBridge(self)
        #: The render job's owner (phase 5b-4): the worker's plain thread, the process, the result generation, the
        #: return codes, the once-a-second status clock and the run card's snapshot. One object owns their order; the
        #: page keeps the widgets, the console, the queue, the compare and the display gates, and reaches the job's
        #: facts through the properties below (the old names, one writer).
        self._job = RenderJobController(self)
        #: The last render-status generation applied to the readouts: the record is rewritten every frame, so
        #: an unchanged one must not repaint the pane - and must not overwrite a status the pane itself set
        #: after it (Paused, Failed) with a stale "Rendering".
        self._status_generation = None
        #: THE compare's owner (phase 5b-5): the source decoder and its thread, the register both producers offer into,
        #: the ask's record, the fill's retry budget and the press ticket. One object owns those facts and the order
        #: they move in; the page keeps the sink and its gates, the display block, the queue, the tail/file followers
        #: and the job, and reaches the compare's facts through the properties below (the old names, one writer).
        self._compare = CompareController(self)
        #: The generation of the pane's current result is the JOB's field now (`_result_generation`, phase 5b-4): the
        #: job, a new file and a served seek mint it, and both pictures must belong to it. The pane enforces the rule;
        #: the page's `_next_result_generation` is still the one place it is announced to the shadow.
        #: The engine runs in SHADOW here (plan P3b): it has its own state and its own effects, and NOTHING it computes
        #: is performed by this page. The engine belongs to `PreviewHost` (phase 5b-6) and is replaced by a fresh one on
        #: every job start (`PreviewHost.set_shadow`), so one job's epoch cannot leak into the next one's log.
        #: Set by the ONE publication point (`_pane_result` / `_pane_result_planes`) when the sink committed a picture;
            #: The pending seek, its generation and the six facts of the one-frame loan live on the bridge now (their
        #: comments moved with them, into `preview/display_bridge.py`). The page keeps the transport, the compare,
        #: the queue and the job; it reaches those facts only through the properties above.
        #: monotonic stamp of the current render, for the "elapsed" half of the progress line
        self._render_started_mono = None
        self.animationHandler = AnimationHandler()
        self.tileUpAnimationHandler = AnimationHandler()
        self.tileDownAnimationHandler = AnimationHandler()
        self.settings = settings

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
        self.setStatus("")
        # The page built its idle plate with the word before this tab existed; the plate keeps its numbers
        # and drops the claim (see `run_card_state_word`).
        self._clear_run_card_idle_word()
        # The glue just hid the pause/kill pair and populated the model combos; the row's hint and the General tab's
        # content are final now, so the page takes one more policy pass (the footer height is read from that row).
        self.page_handles.proc.layoutState.reapplyRequested.emit()

    # -- the queue pane's fields live on `self._queue`; these names stay as the page's read/write surface ----------
    #
    # The controller is the ONE writer. These properties keep the old page-level names working for the module-level
    # helpers (`_queue_field_is_empty`, `_pane_result`, `inputs_of`'s fallback) and for tabs built with
    # `object.__new__` by the harness, which never ran `__init__`.

    def _ensure_queue(self) -> QueuePaneController:
        controller = self.__dict__.get("_queue")
        if controller is None:
            controller = QueuePaneController(self)
            self.__dict__["_queue"] = controller
        return controller

    @property
    def _queue_pane_path(self):
        return self._ensure_queue()._queue_pane_path

    @_queue_pane_path.setter
    def _queue_pane_path(self, value):
        self._ensure_queue()._queue_pane_path = value

    @property
    def _queue_pane_input(self):
        return self._ensure_queue()._queue_pane_input

    @_queue_pane_input.setter
    def _queue_pane_input(self, value):
        self._ensure_queue()._queue_pane_input = value

    @property
    def _queue_pane_output(self):
        return self._ensure_queue()._queue_pane_output

    @_queue_pane_output.setter
    def _queue_pane_output(self, value):
        self._ensure_queue()._queue_pane_output = value

    @property
    def _queue_pane_positions(self):
        return self._ensure_queue()._queue_pane_positions

    @_queue_pane_positions.setter
    def _queue_pane_positions(self, value):
        self._ensure_queue()._queue_pane_positions = value

    @property
    def _queue_pane_position(self):
        return self._ensure_queue()._queue_pane_position

    @_queue_pane_position.setter
    def _queue_pane_position(self, value):
        self._ensure_queue()._queue_pane_position = value

    @property
    def _queue_pane_duration(self):
        return self._ensure_queue()._queue_pane_duration

    @_queue_pane_duration.setter
    def _queue_pane_duration(self, value):
        self._ensure_queue()._queue_pane_duration = value

    @property
    def _queue_pane_decoder(self):
        return self._ensure_queue()._queue_pane_decoder

    @_queue_pane_decoder.setter
    def _queue_pane_decoder(self, value):
        self._ensure_queue()._queue_pane_decoder = value

    @property
    def _queue_pane_decoder_path(self):
        return self._ensure_queue()._queue_pane_decoder_path

    @_queue_pane_decoder_path.setter
    def _queue_pane_decoder_path(self, value):
        self._ensure_queue()._queue_pane_decoder_path = value

    @property
    def _queue_pane_owns(self):
        return self._ensure_queue()._queue_pane_owns

    @_queue_pane_owns.setter
    def _queue_pane_owns(self, value):
        self._ensure_queue()._queue_pane_owns = value

    @property
    def _queue_compare_no_result_for(self):
        return self._ensure_queue()._queue_compare_no_result_for

    @_queue_compare_no_result_for.setter
    def _queue_compare_no_result_for(self, value):
        self._ensure_queue()._queue_compare_no_result_for = value

    # -- the render job's fields live on `self._job`; these names stay as the page's read/write surface --------

    def _ensure_job(self) -> RenderJobController:
        """The page's render job controller - created lazily, so a harness tab that never ran `__init__` has one too."""
        controller = self.__dict__.get("_job")
        if controller is None:
            controller = RenderJobController(self)
            self.__dict__["_job"] = controller
        return controller

    renderProcess = _job_field("renderProcess")
    currentRenderOptions = _job_field("currentRenderOptions")
    return_codes = _job_field("return_codes")
    _result_generation = _job_field("_result_generation")
    _live_status = _job_field("_live_status")
    _run_card_state = _job_field("_run_card_state")
    _run_card_final = _job_field("_run_card_final")

    # -- the compare's fields live on `self._compare`; these names stay as the page's read/write surface -----------
    #
    # The controller is the ONE writer (phase 5b-5). The use cases (`transport`, `supply`, `present`, `seek`) and the
    # harness reach these by their old names, and every one of them lands on the controller's field - there is no page
    # copy to disagree with it.

    def _ensure_compare(self) -> CompareController:
        """The page's compare controller - created lazily, so a harness tab that never ran `__init__` has one too."""
        controller = self.__dict__.get("_compare")
        if controller is None:
            controller = CompareController(self)
            self.__dict__["_compare"] = controller
        return controller

    _source_register = _compare_field("_source_register")
    _source_decoder = _compare_field("_source_decoder")
    _source_decoder_path = _compare_field("_source_decoder_path")
    _source_thread = _compare_field("_source_thread")
    _compare_relay = _compare_field("_compare_relay")
    _compare_watch = _compare_field("_compare_watch")
    _compare_watch_at = _compare_field("_compare_watch_at")
    _compare_ask_generation = _compare_field("_compare_ask_generation")
    _compare_fill_stats = _compare_field("_compare_fill_stats")
    _source_fill_pending = _compare_field("_source_fill_pending")
    _source_fill_tries = _compare_field("_source_fill_tries")
    _source_fill_gave_up = _compare_field("_source_fill_gave_up")
    _source_fill_last = _compare_field("_source_fill_last")
    _compare_from_tick = _compare_field("_compare_from_tick")
    _press = _compare_field("_press")
    _seek_watch = _compare_field("_seek_watch")
    _seek_pressed_at = _compare_field("_seek_pressed_at")
    _seek_target_s = _compare_field("_seek_target_s")
    _seek_target_frame = _compare_field("_seek_target_frame")

    # -- the render job's host surface (the controller calls these, and only these) ----------------------------

    def display(self) -> DisplayBridge:
        """The pane's display channel: the bridge over the block the GUI allocates (host-backed on a harness tab)."""
        return _bridge_for(self)

    def tail(self) -> TailBridge:
        """The live tail's follower (host-backed on a harness tab)."""
        return _follower_for(self, "tail")

    def file(self) -> FileBridge:
        """The finished-file follower (host-backed on a harness tab)."""
        return _follower_for(self, "file")

    def sink(self):
        """The pane's ONE presenter (`preview.sink`): the job never paints around it."""
        return self._preview_sink()

    def pane(self):
        """The widget the result is painted on; None when this tab has no pane to hold."""
        return getattr(getattr(getattr(self, "page_handles", None), "proc", None), "previewLabel", None)

    def update_page(self) -> None:
        """Repaint the readouts a job change just moved (the run card's one writer is `_update_run_card`)."""
        self._update_run_card()

    def log_line(self) -> None:
        """Push the console lines the job left behind (`syncRenderConsole` is the page's one console writer)."""
        self.syncRenderConsole()

    def spawn_render_worker(self, target) -> None:
        """Start the render pass on its own plain thread - the ONE place `Thread` is constructed.

        `Thread` resolves in THIS module, so a harness that fakes `ProcessTab.Thread` still controls the pass
        (`tests/test_process_tab_queue_start.py`); the job controller only supplies the target.
        """
        Thread(target=target).start()

    def borders_box(self, line: str):
        """The crop record in one backend line, for the job's own `BORDERS` read (`parse_borders_line`)."""
        return parse_borders_line(line)

    def notify_failure(self, text: str) -> None:
        """Show the one failure popup a finished pass writes.

        `RegularQTPopup` resolves in THIS module, so a harness that fakes it (`test_display_wiring`) still sees the
        sentence the job built; the job only supplies the text.
        """
        RegularQTPopup(str(text))

    # -- the render job's thin delegators: the old method names, the bodies in `preview/render_job.py` -------------

    def _start_run_card(self) -> None:
        """A new render starts: the job replaces the finished card with this pass's own numbers. Logic: `job`."""
        self._ensure_job().start_card()

    def _freeze_run_card(self, status: str) -> None:
        """The pass is over: the job keeps its LAST numbers on the card, with the honest state word. Logic: `job`."""
        self._ensure_job().freeze_card(status)

    def _clear_run_card(self) -> None:
        """Return the card's snapshot to its idle plate (the page's `_reset_run_card` repaints it). Logic: `job`."""
        self._ensure_job().clear_card()

    def _install_page_layout_glue(self) -> None:
        """The typed edge into the page's layout policy (measured 2026-11-24).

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
        job's end) still reaches the pane on the next tick `_update_run_card` call. The idle word is not a phase: the
        field may hold it (the job's own teardown still states it) and `_run_card_values` blanks it at the card's edge
        (`run_card_state_word`), so no caller has to remember the rule.
        """
        self.status = str(text)
        # The video-state line rides the STATUS write, not only the 100 ms tick: the tick lives with the job
        # (`startGUIUpdate` is called by the render job), so the terminal word - `failed`, or the page's own
        # teardown - would otherwise be the one phase the file never names.
        self._note_video_state()

    # There is no `setProgressDetail`/`progressDetailText` any more: the caption line under the transport row was
    # removed by the user (2026-11-28: "подписи надо убрать было"), and the run card is the ONE place that states the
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

    def _paint_idle_card(self, page) -> None:
        """Paint the idle plate: the numbers at their placeholders and NO phase word (measured 2026-12-04).

        `reset_run_status` is the page's idle writer and it states `Idle`; the word is the one thing the user took off
        the plate, so it is cleared right after the reset. Two public page calls instead of a private field write: the
        page stays the only writer of its own label.
        """
        page.reset_run_status()
        page.set_run_status(status="")

    def _clear_run_card_idle_word(self) -> None:
        """Take the page's own built-in `Idle` off the card before any job has run.

        The page builds its idle plate with the word (`GeneralSettingsPage.__init__`), and this tab is constructed
        right after it. Nothing else in this file paints the label, so one clear here covers the state the user sees
        before the first render (the tick's idle branch runs through `_paint_idle_card` from then on).
        """
        page = self._general_settings_page()
        if page is not None:
            page.set_run_status(status="")

    def _run_card_values(self) -> tuple:
        """The run card's numbers as ONE comparable tuple, from the state this tick already carries.

        `("idle",)` means nothing has run in this pass. Otherwise: (frame, total, percent, eta, fps, status, elapsed),
        with one rule about WHOSE numbers they are - a live render's clock (`_render_started_mono`) while one runs, and
        the FINISHED job's frozen snapshot (`_freeze_run_card`) when none does. The finished job's numbers are the state
        the user asked for (measured 2026-12-02): `493 / 493, 100 %, 24 fps, 0:12:34 elapsed, Idle` stays on the card
        until another render starts, the queue is cleared or a clip is loaded - reading "no render is live" as "nothing
        happened" threw exactly those numbers away.

        Nothing here asks the backend or re-reads a label: `currentFrame`/`max_value`/`fps`/`eta` are what
        `_sync_render_status` just wrote, the percent is that same frame/total pair, and `elapsed` is the clock the
        detail line uses, in the card's `h:mm:ss` shape (the mockup's "0:00:08 elapsed").
        """
        started = self._render_started_mono
        if started is None:
            frozen = getattr(self, "_run_card_final", None)
            if frozen is None:
                return ("idle",)
            # The frozen snapshot is the JOB's tuple, and the job states `Idle` when the pass ended cleanly: the card
            # keeps every number and loses only the word (measured 2026-12-04).
            return frozen[:5] + (run_card_state_word(frozen[5]),) + tuple(frozen[6:])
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
            fps_number(getattr(self, "fps_value", 0.0) or self.fps),
            run_card_state_word(self.status),
            format_eta(max(0.0, time.monotonic() - started)),
        )

    def _reset_run_card(self) -> None:
        """Return the card to its idle plate - the EXCEPTION, for the three events that make a finished job history.

        The card is the transport's plate: it is on screen with no clip loaded too, so the repaint is unconditional (a
        hidden-tree guard here would leave the last job's numbers on the one card the user can still press). The
        snapshot half is the job's (`_clear_run_card`); the widget half is the settings page's.
        """
        if getattr(self, "_run_card_final", None) is None:
            return              # nothing frozen: the tick's own idle branch already owns the card
        self._clear_run_card()
        page = self._general_settings_page()
        if page is not None:
            self._paint_idle_card(page)

    def _on_input_file_changed(self) -> None:
        """A clip was loaded anew: the finished job's numbers describe the PREVIOUS file, so the card returns to idle.

        The page's own `set_video_info` already resets its counters when the clip changes (a new `Frame Count:`, or no
        clip at all), and without this the tab would re-state the old job's snapshot over it on the next tick. Wired in
        `QConnect` to the input field's own `textChanged`, beside the window's `loadVideo`.
        """
        self._reset_run_card()

    def _queue_task_state(self):
        """The queue's one task state (fps + this task's clock + percent), or None when this host has no queue.

        The log line and the run card are READERS of it (defect 3/10). Reached through the model the glue already
        holds, so the two surfaces and the queue row describe the same task at the same moment - a preview render with
        no queue row answers None and the callers fall back to the tick's own numbers.
        """
        queue = getattr(getattr(self, "parent", None), "renderQueue", None)
        getter = getattr(queue, "current_task_state", None)
        if not callable(getter):
            return None
        return getter()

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

        Every picture route (`_pane_result`, `_pane_result_planes`) hands the sink a `source` name; the sink hands the
        picture's triple to `_admit_picture`, which builds the pane's one snapshot and asks `preview.decision.may_paint`
        once (`build_sink` wires that callable). The page no longer supplies a second refusal reason: the verdict names
        it, so a pan is `panning` and a stale epoch is `serial` from the same read that refused it. Logic:
        `PreviewHost.sink` - the presenter's state lives there since phase 5b-6, and this is its name on the page.
        """
        return self._ensure_host().sink()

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

    def _shadow_view(self, *, paused=None, minted=None, serial=None,
                     source=_SHADOW_AUTO) -> MismatchView:
        """The page's honest report for one event; `None` means the page did not report that field.

        There is no `admitted` field any more (3f step 4): a picture's admission is the engine's own decision at its
        funnel, so the page never reports a second verdict for the shadow to compare against.
        """
        if source is _SHADOW_AUTO:
            source = self._shadow_sink_source()
        if paused is None:
            paused = bool(getattr(self, "_preview_paused", True))
        if serial is None:
            serial = int(getattr(self, "_result_generation", 0))
        return MismatchView(source=source, paused=paused, serial=serial, minted=minted)

    def _shadow_policy_source(self):
        """The USER table's answer right now (`feed`/`tail`/`file`/`queue`/`None`) - a decision, not a memory.

        `_shadow_sink_source` answers with the producer of the last picture. For an event that is about WHO
        owns the pane (a tab hand-over, a clear) that is the picture being dropped, so comparing against it would report
        a disagreement the page does not have; the user table is the page's answer to the same question the engine's
        `source` asks.
        """
        # The SEED, not the adopted name: `_active_picture_source` answers the engine once it has spoken, and comparing
        # the engine with itself hides every disagreement (3f step 1).
        reader = getattr(self, "_owner_table_source", None)
        override = self.__dict__.get("_active_picture_source")
        if callable(override):
            # A harness double replaces the page's whole answer on the INSTANCE (it has no adoption and no owner
            # table fields); its own name IS the policy the engine must be told about.
            reader = override
        if not callable(reader):
            reader = getattr(self, "_active_picture_source", None)
        if not callable(reader):
            return None
        try:
            return reader()
        except Exception:
            return None

    def _shadow_owner_named(self) -> None:
        """Tell the engine when the USER TABLE's painter changed (3d run 6, level 2).

        A job can begin while the queue's field is empty, and the pane's owner flips to `QUEUE_FILE` later, when a
        row fills the field; without this the engine kept the old painter (`source=file->queue`,
        `engine=refuse page=admit`). This observes the policy's own answer, idempotently: a change is an event, the
        same painter is nothing. Ownership changes never come from a tab switch any more - the queue owns the pane
        while its item is selected and queued, on any settings page.
        """
        shadow = getattr(self, "_shadow", None)
        if shadow is None:
            return
        try:
            # The SEED, not the adopted name (3f step 1): after adoption `_active_picture_source` answers the engine,
            # so reading it here would compare the engine with itself and never report the user change this exists
            # for. `_shadow_policy_source` is the user table's own answer, which is what `OwnerNamed` carries.
            source = source_of(self._shadow_policy_source())
            current = shadow.state.source
            # `OwnerNamed.queue_empty` is the OTHER half of the same fact, and it is the engine's only refusal for an
            # empty field: every producer states it rather than leaning on the dataclass default. Read through the one
            # adapter the user table itself uses (`inputs.queue_has_item`), so this read and the policy's cannot
            # disagree about what the field holds. Two snapshots and not one because the policy's is built inside
            # `_shadow_policy_source`; both run on the GUI thread with no event-loop turn between them.
            empty = not inputs_of(self).queue_has_item
            was_empty = bool(shadow.state.queue_empty)
        except Exception:
            return
        if source is current and (source is not Source.QUEUE or empty == was_empty):
            return
        self._shadow_observe(OwnerNamed(source=source, queue_empty=empty), MismatchView(source=source.value))

    def _shadow_owner_view(self) -> MismatchView:
        """A `MismatchView` for an OWNERSHIP event: the policy's name, the page's hold and its generation."""
        return self._shadow_view(source=self._shadow_policy_source())

    def _shadow_hold_sync(self) -> None:
        """Tell the engine the page's hold when the two differ - a state-only write it did not hear.

        `PreviewHost.set_held` is the hold's write for a job start/stop and the queue's tab switch: state only, by
        design, because it may run on the render's worker thread. Every ordinary path then announces the hold with a
        job/tab event, but a stopped pass's hand-over (`hold(tab, True)` then a file open, whose `JobFinished` carries
        no completed result) does not. The phase reads the engine's `paused`, so a stale copy would paint PLAYING over
        a held pane (measured in the wave's own review, not live). The page owns the flag and reports it; the engine
        still holds it.
        """
        shadow = getattr(self, "_shadow", None)
        if shadow is None:
            return
        try:
            paused = bool(self._preview_paused)
            if bool(shadow.state.paused) == paused:
                return
        except Exception:
            return
        self._shadow_observe(PauseToggled(paused=paused), MismatchView(paused=paused))

    def _shadow_display_attached(self) -> None:
        """Tell the engine whether the display block can serve THIS job's pictures (wave W4c2, B.8).

        `JobStarted` carries a start-time snapshot, and for a PREVIEW nothing else names the block (the user table
        answers `NONE` for it by construction), so a late attach was invisible: the job ran with `source=NONE` and the
        block's answer to a press was refused. The fact is live - `inputs_of` reads `display.attached` and the process
        - and the engine keeps it as `feed`, the fallback a failed tail hands the pane to.
        """
        shadow = getattr(self, "_shadow", None)
        if shadow is None:
            return
        inputs = inputs_of(self)
        available = bool(inputs.display_attached)
        rendering = bool(inputs.rendering)
        try:
            if bool(shadow.state.feed) == bool(available and rendering):
                return
        except (AttributeError, TypeError, ValueError):
            pass
        self._shadow_observe(DisplayAttached(available=available, rendering=rendering), MismatchView())

    def _shadow_source_preview(self, active: bool) -> None:
        """Tell the engine whether the pane plays a queued item's own source (wave W4c2, B.5).

        The page is the only reader of the queue's fields and the render's state, so it computes the answer once per
        push and the engine keeps the copy: `_preview_seek_ceiling` reads it back instead of re-deriving the same rule
        a second time in the same tick. A page with no engine has nothing to tell and no second answer to give.
        """
        shadow = getattr(self, "_shadow", None)
        if shadow is None:
            return
        try:
            if bool(shadow.state.source_preview) == bool(active):
                return
        except (AttributeError, TypeError, ValueError):
            pass
        self._shadow_observe(SourcePreview(active=bool(active)), MismatchView())

    def _engine_source_preview(self) -> bool:
        """The ENGINE's copy of the source-preview fact, or the page's own rule for a page with no engine.

        One writer (the page's predicate, announced through `SourcePreview`), one reader (this copy): the fact used to
        be re-derived by every caller in a tick, and `reachable()` had no copy of it at all (wave W4c2, B.5).
        """
        shadow = getattr(self, "_shadow", None)
        if shadow is None:
            return bool(self._queue_source_preview())
        try:
            return bool(shadow.state.source_preview)
        except Exception:
            return bool(self._queue_source_preview())

    def _shadow_progressed(self, *, produced: float, duration: float, reach: float | None, playhead: float,
                           fps: float, showable: bool, failed: bool) -> None:
        """Tell the engine the clip's numbers (wave W4c1): the phase's facts, as ONE event.

        The page is the only reader of the renderer's counters and of the row's status, so it reports them; the engine
        is the one place the phase is derived from them (`EngineState.phase`). Nothing is performed for the event - a
        reading has no effect - and a page with no engine has nothing to tell.
        """
        shadow = getattr(self, "_shadow", None)
        if shadow is None:
            return
        try:
            current = shadow.state
            shown_reach = None if current.reach is None else max(0.0, float(current.reach))
            wanted_reach = None if reach is None else max(0.0, float(reach))
            if (max(0.0, float(current.produced)) == max(0.0, float(produced))
                    and max(0.0, float(current.duration)) == max(0.0, float(duration))
                    and shown_reach == wanted_reach
                    and max(0.0, float(current.playhead)) == max(0.0, float(playhead))
                    and max(0.0, float(current.fps)) == max(0.0, float(fps))
                    and bool(current.showable) == bool(showable)
                    and bool(current.failed) == bool(failed)):
                return
        except (AttributeError, TypeError, ValueError):
            pass
        self._shadow_observe(
            Progressed(produced=float(produced), duration=float(duration), reach=reach,
                       playhead=float(playhead), fps=float(fps), showable=bool(showable), failed=bool(failed)),
            MismatchView())

    def _engine_phase(self):
        """The phase the ENGINE names for the facts just pushed, or `None` when this page carries no engine.

        `None` is "not reported", not a phase: the controller then falls back to the same rule over its own snapshot
        (a hand-built page with no engine, or the command path between two pushes). The answer is READ, never stored
        here - the controller is the one writer of `PreviewState.phase`. Logic: `PreviewHost.phase`.
        """
        if getattr(self, "_shadow", None) is None:
            return None
        return self._ensure_host().phase()

    def _engine_not_ready(self):
        """The plate's answer from the ENGINE, or `None` when this page carries no engine (wave W4c1's `phase` pattern).

        The rule is `engine.plate_of` (one decision): the snapshot derivation in the controller is only the fallback
        for a state that reported no answer, so the page must not re-spell "not ready" here.
        """
        if getattr(self, "_shadow", None) is None:
            return None
        return self._ensure_host().not_ready()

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

    def _shadow_frame_shown(self, moment: float) -> None:
        """Tell the engine which moment the pane ACCEPTED (wave W4b): its baseline derives from the picture on screen."""
        if getattr(self, "_shadow", None) is None:
            return
        self._shadow_observe(FrameShown(moment=float(moment)), MismatchView())

    def _shadow_loan_closed(self, why: str = "") -> None:
        """Tell the engine the page CLOSED its ask (wave W4b): the close reaches both copies, or neither.

        The ask is a fact the page WRITES, so its close is announced here for the same reason `_shadow_loan_asked`
        announces the open. A page that keeps no engine has nothing to tell and must not build one - the guard is this
        object's, not the use case's, because the engine is (`_ensure_host`).
        """
        if getattr(self, "_shadow", None) is None:
            return
        self._shadow_observe(LoanClosed(Source.FEED), MismatchView())

    def _shadow_observe(self, event, view: MismatchView) -> None:
        """Hand one event and the page's verdict to the shadow; its effects are discarded, never performed.

        Logic: `PreviewHost.observe` - the engine and its reader are the presenter's state since phase 5b-6.
        """
        self._ensure_host().observe(event, view)

    def _decide_frame(self, source: str, moment=None, seek_answer=None, serial=None) -> bool:
        """3f STEP 2 (adopted): the ENGINE's verdict for one picture - `True` or `False`, never a third answer.

        A page that paints owns its presenter; without one `PreviewHost.decide` raises `NoPresenter` (wave W3b). The
        old `None` - "this page has no engine, keep the older gates" - let a hand-built double decide by a second rule
        that read exactly like a migrated one. The event is applied ONCE here, so an adopting route must not also
        observe the frame.

        `serial` is the PRODUCER's stamp when the route has one (wave W2): rule 1 then refuses a superseded instance's
        picture. The display feed names no stamp and keeps the page's number, which is what its own seek generation
        is checked against.
        """
        named = source_of(source)
        event = FrameArrived(source=named,
                             serial=int(getattr(self, "_result_generation", 0) if serial is None else serial),
                             moment=None if moment is None else float(moment),
                             seek_answer=None if seek_answer is None else int(seek_answer),
                             # W4b: the pane's OWN tolerance at this picture, so the engine's moment rule and the
                             # pane's `decision.may_paint` judge with one number (the engine used to keep a copy that
                             # only a `LoanAsked` ever wrote, and stayed 0.0 until somebody pressed).
                             half_frame=self._shadow_half_frame())
        return self._ensure_host().decide(event)

    def _owner(self):
        """The page-side name for the ONE owner read: a typed snapshot, then the pure policy.

        Every call site uses `_owner_of` (this body): no second `getattr` on the live page, no two reads in one frame
        disagreeing - including frame handlers the harness calls unbound on a duck-typed tab. The snapshot is NOT
        cached: a one-frame loan lives for one paint, and a stale owner would refuse it (see `_push_preview_state`).
        Logic: `PreviewHost.owner` - the snapshot is the presenter's read since phase 5b-6.
        """
        return self._ensure_host().owner()

    def _pane_decision_state(self, *, moment=None, paused=False, seek_pending=None, epoch=None,
                             half_frame=0.0, pair_required=False, names_seek=False,
                             seek_generation=None):
        """The pane's ONE frozen answer, read from one `PreviewInputs` snapshot.

        The page owns the user facts (who paints, is the field empty, is the gesture running) and the transport hold;
        the widget owns the epoch and the moment. Every caller of `decision.may_paint` receives this snapshot, so no
        second read of the page can answer a different frame's question.
        """
        inputs = inputs_of(self)
        owner = owner_of(inputs)
        painter = _named_painter(self, inputs, owner)
        # `may_paint` is the feed's permission: a decoder's picture is not subject to it.
        permitted = bool(owner.may_paint) if painter == FEED else True
        bridge = _bridge_for(self) if names_seek else None
        return decision.PaneState(
            painter=painter,
            permitted=permitted,
            queue_empty=decision.queue_field_empty(inputs),
            panning=bool(inputs.panning),
            epoch=int(getattr(self, "_result_generation", 0) if epoch is None else epoch),
            moment=moment,
            half_frame=float(half_frame),
            paused=bool(paused),
            seek_pending=bool(inputs.seek_pending if seek_pending is None else seek_pending),
            seek_generation=(getattr(self, "_seek_generation", None)
                             if seek_generation is None else seek_generation),
            names_seek=bool(names_seek and bridge is not None and bridge.picture_names_its_seek()),
            pair_required=bool(pair_required),
        )

    def _admit_picture(self, picture, *, name_only: bool = False):
        """THE commit gate: hand one `decision.Picture` to the ONE comparison and answer its verdict.

        The sink calls this (through `build_sink`) and so does every route that asks a name question. The snapshot's
        moment is `None` on purpose: the pane's own moment baseline is the PANE's fact, read by the pane itself, so
        this commit gate owns source, permission, the empty field, the epoch and the hold - never a second baseline.

        `name_only=True` is a producer's "may this SOURCE produce at all" question (the sink's `accepts`): it has no
        picture identity, so the hold and the ask's answer are not its to answer - only source, permission, the empty
        field and the epoch. The transport facts are read ONCE here: the page's hold and pending ask, plus - for a
        hand-built page whose start effects were only observed - the engine's own loan, which is the same ask. The
        display bridge therefore needs no second entry point: it hands this method the feed picture and the one answer
        covers it.
        """
        if name_only:
            state = self._pane_decision_state(paused=False, seek_pending=False, seek_generation=None,
                                             names_seek=False)
            return decision.may_paint(decision.Picture(source=picture.source, epoch=picture.epoch), state)
        seek_pending = bool(getattr(self, "_display_seek_pending", False))
        seek_generation = getattr(self, "_seek_generation", None)
        shadow = getattr(self, "_shadow", None)
        if shadow is not None:
            try:
                if not seek_pending and shadow.state.loan_pending and shadow.state.loan_source is Source.FEED:
                    seek_pending = True
                if seek_generation is None:
                    seek_generation = shadow.state.loan_seek
            except Exception:
                pass
        state = self._pane_decision_state(
            paused=bool(getattr(self, "_preview_paused", True)),
            seek_pending=seek_pending,
            seek_generation=seek_generation,
            names_seek=(str(getattr(picture, "source", "")) == FEED),
        )
        return decision.may_paint(picture, state)

    def _refuse_picture(self, source, verdict) -> None:
        """Let the ONE presenter count and name a refusal the bridge decided before it could commit.

        The refusal belongs to the sink (one counter, one `sink drop why=...` line), even when the picture never
        reaches it: the display route asks the comparison first, and a pan would otherwise stand the feed down
        silently. The sink holds no second rule here - it is handed the verdict it must report.
        """
        sink = getattr(self, "_sink", None)
        record = getattr(sink, "refuse", None)
        if not callable(record):
            return
        try:
            record(source, verdict)
        except Exception:
            pass

    def _active_picture_source(self):
        """The painter's NAME for the sink: the ENGINE's answer once it has spoken, else the user table's.

        `may_paint` is the feed's permission (`owner_of`), so it maps to `feed` - including a PREVIEW's one-frame seek
        answer, where the tail owns the pane but the block may paint exactly the frame the press asked for. Without
        that frame the tail's own offers are `tail`/`file`; the queue item's decoder is `queue`.

        PLAN 3F STEP 1 (adoption): the engine is fed every owner change (`OwnerNamed`, `JobStarted`,
        `JobFinished`) and its `source` is the one decision, so it names the painter here once it has one; the user
        table stays as the SEED for the first frame of a job and for a page that never observed (a harness double).
        `NONE` means "nobody named yet" and falls through - it never means "refuse everything".

        W3: the NAME is all this returns. It used to re-AND `may_paint` for `feed`, which made a pan answer `None` and
        the sink report `why=source`; the permission is the one comparison's input now.
        """
        inputs = inputs_of(self)
        return _named_painter(self, inputs, owner_of(inputs))

    def _owner_table_source(self):
        """The USER TABLE's decision as a sink source name (`None` = nobody may present now) - the adoption's seed.

        This is the page's own answer, before the engine is consulted: `_shadow_policy_source` compares the engine
        against this, never against the adopted name (reading `_active_picture_source` there would compare the engine
        with itself and hide the very disagreement the shadow exists to report).
        """
        return _owner_table_source(self)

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
        # THE FALLBACK (measured 2026-12-02): a live render must never leave the pane empty. When no source has
        # painted yet (the engine is loading, a seek publish failed, a block never attached) the sink decodes
        # frame 0 of the input locally and shows it. It stops asking the moment a real source paints.
        process = getattr(self, "renderProcess", None)
        if process is not None and process.poll() is None:
            source = str(getattr(getattr(self, "currentRenderOptions", None), "inputFile", "") or "")
            # ... EXCEPT while a moment is PARKED: the dark "not processed" plate is a picture the page chose for
            # that time (`_show_unprocessed`), and its recovery is the bounded re-ask from this tick
            # (`_reask_parked_moment`). Asking for the fallback there would paint frame 0 of the clip over the band
            # the strip says is unproduced - the decode the plate exists to avoid (measured 2026-12-08) - and
            # `ensure_poster` would also drop the sink's cleared latch.
            if source and getattr(self, "_parked_moment", None) is None:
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
            self._paint_idle_card(page)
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

        The signal handlers coalesce onto the NEXT event-loop turn on purpose: reading the settings-backed facts
        (quality preset, the four-state reuse selector) inside the emission would report the value from before
        the click. A turn later the widgets already hold the user's choice and `pipeline_facts` reads them.
        """
        general = self.page_handles.general
        for signal in (
            general.interpolateCheckBox.toggled,
            general.decompressCheckBox.toggled,
            general.denoiseCheckBox.toggled,
            general.deblurCheckBox.toggled,
            general.upscaleCheckBox.toggled,
            general.reuseMode.currentIndexChanged,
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
          `build_command` turns into `--quality_preset`, `--no_temporal_reuse` and
          `--temporal_reuse_statistic auto|coarse`.
        """
        from ..pages.general_settings import PipelineFacts, PipelineStage

        general = self.page_handles.general if general is None else general
        settings = self.settings if settings is None else settings

        # The render's plan is the QUEUED item's RenderOptions; the live widgets are the draft for the next Add.
        # Reading the live widgets alone made a Denoise switched on after the item was added look like the queued
        # render would run it (live finding 2026-12-14: ribbon Denoise, queue item "Upscale 2x").
        selected = self._selected_queue_options()
        if selected is not None:
            return PipelineFacts.from_render_options(
                selected, self._model_tables(selected.backend), settings)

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
        # The controls show the pending edit (the store keeps the last applied value until Apply); the ribbon states
        # what the next render will actually run, so read the widgets when the surface carries them. The command's
        # own rule still applies: an unknown preset is "best", never whatever the file or a stale combo happens to say.
        preset_control = getattr(general, "qualityPresetComboBox", None)
        if preset_control is not None and hasattr(preset_control, "currentData"):
            chosen_preset = preset_control.currentData()
            preset = str(chosen_preset if chosen_preset is not None else stored.get("quality_preset", "best"))
        else:
            preset = str(stored.get("quality_preset", "best"))
        if preset not in allowed.get("quality_preset", (preset,)):
            preset = "best"
        reuse_control = getattr(general, "reuseMode", None)
        if reuse_control is not None and hasattr(reuse_control, "currentData"):
            mode = str(reuse_control.currentData())
            reuse = mode != "off"
            by_cel = mode == "coarse"
        else:
            reuse = str(stored.get("temporal_reuse", "True")) != "False"
            by_cel = reuse and str(stored.get("temporal_reuse_statistic", "auto")) == "coarse"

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

    def _selected_queue_options(self):
        """The RenderOptions of the selected queue row, or None: the render's plan, not the live draft."""
        queue = getattr(getattr(self, "parent", None), "renderQueue", None)
        page = getattr(self, "page_handles", None)
        table = getattr(getattr(page, "queue", None), "renderQueueListWidget", None)
        if queue is None or table is None:
            return None
        row = table.currentRow()
        jobs = queue.getQueue()
        if 0 <= row < len(jobs):
            return jobs[row]
        return None

    @staticmethod
    def _model_tables(backend: str):
        """The backend's model tables for the file -> display-name mapping; empty when unavailable."""
        try:
            from ..use_cases.models import getModels
            return getModels(backend)
        except Exception:
            return ()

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
            from ...models.ModelHandler import getModels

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

    def retranslateModels(self) -> None:
        """Refresh the five model combos from `getModels` after a language switch, preserving selected indices.

        A switch changes every catalogue display label at once, so matching the old selection by text would lose the
        chosen model; the selected index is the stable fact a language switch keeps. The general page's `retranslate`
        invokes this through its optional `_retranslate_models` hook (registered by `_register_model_retranslate_hook`).
        """
        handles = getattr(getattr(self, "page_handles", None), "general", None)
        if handles is None:
            return
        try:
            backend = handles.backendComboBox.currentText()
            tables = getModels(backend)
            interpolate, upscale, deblur, denoise, decompress = tables[:5]
        except Exception:
            return
        previous_restoring = getattr(self, "_restoring_model_combos", False)
        self._restoring_model_combos = True
        try:
            for combo, models in (
                (getattr(handles, "interpolateModelComboBox", None), interpolate),
                (getattr(handles, "upscaleModelComboBox", None), upscale),
                (getattr(handles, "deblurModelComboBox", None), deblur),
                (getattr(handles, "denoiseModelComboBox", None), denoise),
                (getattr(handles, "decompressModelComboBox", None), decompress),
            ):
                if combo is None:
                    continue
                try:
                    index = combo.currentIndex()
                    block = getattr(combo, "blockSignals", None)
                    if callable(block):
                        block(True)
                    try:
                        combo.clear()
                        combo.addItems(list(models.keys()))
                        if index < 0:
                            combo.setCurrentIndex(-1)
                        elif combo.count():
                            combo.setCurrentIndex(min(index, combo.count() - 1))
                    finally:
                        if callable(block):
                            block(False)
                except Exception:
                    continue
        finally:
            self._restoring_model_combos = previous_restoring

    def _register_model_retranslate_hook(self) -> None:
        """Register `retranslateModels` on the General page (and its typed handles) for language switches."""
        hook = self.retranslateModels
        handles = getattr(getattr(self, "page_handles", None), "general", None)
        if handles is not None:
            try:
                handles._retranslate_models = hook
            except (AttributeError, TypeError):
                try:
                    object.__setattr__(handles, "_retranslate_models", hook)
                except (AttributeError, TypeError):
                    pass
        page = self._general_settings_page()
        if page is not None:
            page._retranslate_models = hook

    def _persist_stage_model(self, combo, key: str) -> None:
        """Remember a user-made stage-card model change as its raw English label, immediately.

        Programmatic fills, restores and language retranslations set `_restoring_model_combos` so none of them can
        overwrite the user's stored choice. A stored value already equal to the raw selection is left alone (no extra
        file write on a redundant signal).
        """
        if getattr(self, "_restoring_model_combos", False):
            return
        settings = getattr(self, "settings", None)
        writer = getattr(settings, "writeSetting", None)
        if not callable(writer):
            return
        try:
            text = combo.currentText()
        except Exception:
            return
        raw = _raw_stage_model_label(text)
        if not raw or str(settings.settings.get(key, "")) == raw:
            return
        writer(key, raw)

    def populateModels(self, backend, preserve_selection: bool = False) -> dict:
        """
        returns
        the current models available given a method (interpolate, upscale) and a backend (ncnn, tensorrt, pytorch)

        Every stage-card combo restores its remembered model from settings when that model is in the current catalogue,
        matching raw or translated display labels. `preserve_selection` is the refresh path: an import rebuilds the
        lists, and the model the user was on stays chosen when the new catalogue still has it, falling back through the
        remembered model to the default when it is gone. A backend SWITCH restores the remembered model (or the prior
        default when none is available), because the old widget text may name a different model on the new backend.
        """
        tables = getModels(backend)
        if not tables or len(tables) < 5:
            return {}
        interpolateModels, upscaleModels, deblurModels, denoiseModels, decompressModels = tables[:5]
        general = self.page_handles.general
        entries = _stage_model_combos(general)
        if len(entries) != len(STAGE_MODEL_COMBO_KEYS):
            return {}
        chosen = {combo: combo.currentText() for combo, _ in entries} if preserve_selection else {}
        previous_restoring = getattr(self, "_restoring_model_combos", False)
        self._restoring_model_combos = True
        try:
            for combo, _key in entries:
                combo.clear()
            interpolate = list(interpolateModels.keys())
            general.interpolateModelComboBox.addItems(interpolate)
            if interpolate:
                general.interpolateModelComboBox.setCurrentIndex(len(interpolate) - 1)
            general.upscaleModelComboBox.addItems(list(upscaleModels.keys()))
            # The first entry is not a default, it is an accident of the file listing: with a 4x model on top, a 2x request
            # ran the 4x forward pass and downscaled its 5760x4320 output - 668.7 ms/frame against 75.2 ms/frame for the
            # installed 2x model on the same clip (measured 2026-11-23). A model whose
            # own scale is the requested one costs a fraction and produces the same picture at that scale.
            self.prefer_scale_matched_model()
            general.deblurModelComboBox.addItems(list(deblurModels.keys()))
            general.denoiseModelComboBox.addItems(list(denoiseModels.keys()))
            general.decompressModelComboBox.addItems(list(decompressModels.keys()))
            stored = getattr(getattr(self, "settings", None), "settings", {}) or {}
            for combo, key in entries:
                candidates = []
                if preserve_selection and chosen.get(combo):
                    candidates.append(chosen[combo])
                remembered = str(stored.get(key, "") or "")
                if remembered:
                    candidates.append(remembered)
                for label in candidates:
                    index = _find_stage_model_index(combo, label)
                    if index >= 0:
                        combo.setCurrentIndex(index)
                        break
        finally:
            self._restoring_model_combos = previous_restoring

    def refreshModels(self) -> bool:
        """Start a BACKGROUND re-read of the models tree; True once a job is running.

        The ONE refresh entry the import buttons call: `ModelHandler.rescanCustomModels` owns the tree read and
        `populateModels` owns the fill, so no page lists the catalogue itself and there is no second merge.
        The scan used to run on the GUI thread - and every uncached model in it cost a bundled-interpreter
        probe subprocess (torch import, seconds each), freezing the window on every first import. It now runs
        on the thread pool (the fast-seek one-shot's idiom: QThreadPool + a zero-timer hop back on a widget
        context); the lists are rebuilt only when the scan lands, and a scan that changed nothing leaves them
        exactly as they were (a cancelled or failed import, a re-imported name). A second import while a scan
        is in flight queues one more pass instead of overlapping cache writes.
        """
        if getattr(self, "_models_refreshing", False):
            self._models_refresh_pending = True
            return True
        self._models_refreshing = True
        from PySide6.QtCore import QThreadPool, QRunnable, QTimer

        from ...models.ModelHandler import rescanCustomModels

        context = self.page_handles.general.upscaleModelComboBox

        class _Rescan(QRunnable):
            def run(inner) -> None:  # pragma: no cover - a worker hop, exercised by the import tests
                try:
                    changed = rescanCustomModels()
                except Exception:
                    changed = False
                QTimer.singleShot(0, context, lambda: self._after_models_rescanned(changed))

        QThreadPool.globalInstance().start(_Rescan())
        return True

    def _after_models_rescanned(self, changed: bool) -> None:
        """The scan landed (GUI thread): rebuild the lists only when the catalogue actually changed."""
        self._models_refreshing = False
        if changed:
            self.populateModels(self.page_handles.general.backendComboBox.currentText(), preserve_selection=True)
            # The imported name is now in the tables `getCurrentRenderOptions` indexes when the render starts; the card's
            # facts and the pane's plan follow the same change.
            self.parent.updateVideoGUIDetails()
        if getattr(self, "_models_refresh_pending", False):
            self._models_refresh_pending = False
            self.refreshModels()

    def _importCustomModel(self, format: str) -> None:
        """The upscale card's two import buttons: one dialog, then the lists in place.

        `MainWindow.importCustomModel` owns the file dialog and the copy into the models tree (unchanged); the only
        thing that used to follow it was an instruction to restart the app. The refresh replaces that instruction:
        a cancelled or failed import changes nothing on disk, so `refreshModels` returns without touching a list.
        """
        self.parent.importCustomModel(format)
        self.refreshModels()

    def prefer_scale_matched_model(self) -> None:
        """Select the first upscale model whose own scale IS the requested one (a default, not a policy).

        Only the default: the remembered `last_upscale_model` wins when it is in the current catalogue, then the
        scale-matched entry; either way the choice is a saved setting, not a transient widget selection.
        """
        import re

        combo = self.page_handles.general.upscaleModelComboBox
        if combo.count() == 0:
            return
        remembered = str(self.settings.settings.get("last_upscale_model", "") or "")
        if remembered:
            index = combo.findText(remembered)
            if index < 0:
                from ...models import ModelHandler

                shown = getattr(ModelHandler, "display_model_label", lambda label: label)(remembered)
                if shown != remembered:
                    index = combo.findText(shown)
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

    def _install_queue_view(self) -> None:
        """Build the store's GUI view and hand it to the model (Q1).

        `RenderQueue` owns data only; this adapter owns the table write and the page's repaint. The store calls its
        one hook after every mutation, so a row added, removed, moved, re-queued or a status written by the render
        thread all reach the table and both card mirrors the same way. Created before `installQueueRows` because the
        row source resolves the model's list through the view (`RenderQueue.list_widget`).
        """
        from ..queue.queue_view import QueueView

        queue = getattr(getattr(self, "parent", None), "renderQueue", None)
        handles = getattr(getattr(self, "page_handles", None), "queue", None)
        table = getattr(handles, "renderQueueListWidget", None)
        setter = getattr(queue, "set_view", None)
        if queue is None or table is None or not callable(setter):
            return
        self._queue_view = QueueView(table, refresh=self.refreshQueueRows, names=queue.get_names)
        setter(self._queue_view)

    def installQueueRows(self) -> None:
        """One painter object feeds BOTH views of the queue - and it is a model handle, not a painter.

        Both hosts are `RenderQueueTable` (the Render Queue tab and the video-info pane's compact card; one widget
        rather than two renderers, 2026-12-02). The glue still builds ONE `queue_row_painter`, because the painter
        carries the queue it was built for (`QueueRowPainter.source`): handing the same object to both tables is what
        binds them to one model, and `RenderQueueTable.set_row_painter` takes that `.source` and nothing else - neither
        table calls the painter to draw a row. The card's pin is wired here too, because selecting an inner tab is the
        page's glue business, not the page's (the page does not know `processSettingsContainer`).
        """
        from ..widgets.queue_table import QUEUE_THUMB_H_PX, QUEUE_THUMB_W_PX, queue_row_painter, queue_tooltip
        from ...preview.transport import fast_seek

        queue = self.parent.renderQueue
        paint = queue_row_painter(queue)
        tip = queue_tooltip(queue)

        def thumb_provider(path):
            """The row's 64x36 still: the middle frame of the queued FILE, or None when there is no answer.

            THE GLUE owns this decoder (a widget module must not import ffmpeg). It is handed to both
            tables as ONE provider; each table's cache calls it on that cache's pool thread, never here
            on the GUI thread. The moment is the source's `videoFrameCount / videoFps` over two - the
            queue's own duration, no probe of the file - and the picture comes back through the app's
            existing one-shot still route, capped to the row's box. A path with no job, no usable
            duration or no decoded frame answers None, which leaves the row's film-glyph plate in place.
            """
            source = str(path or "")
            if not source:
                return None
            # THIS RUNS ON THE CACHE'S POOL THREAD, not here: the model may be replacing its rows while the decode
            # is queued, and walking the live list from another thread is how a thumbnail becomes a `RuntimeError`
            # and a frame that silently never arrives. Snapshot it and treat any failure as "no answer" - a plate
            # is a worse picture, not a broken queue.
            try:
                jobs = list(queue.getQueue())
                job = next((item for item in jobs if str(getattr(item, "inputFile", "") or "") == source), None)
            except Exception:  # pragma: no cover - a queue double without the accessor, or a row replaced mid-copy
                return None
            if job is None:
                return None
            try:
                frames = float(getattr(job, "videoFrameCount", 0) or 0)
                fps = float(getattr(job, "videoFps", 0) or 0)
                if frames <= 0 or fps <= 0:
                    return None
                seconds = frames / fps / 2.0
                size = (int(getattr(job, "videoWidth", 0) or 0), int(getattr(job, "videoHeight", 0) or 0))
                return fast_seek.decode_once(source, seconds,
                                             (QUEUE_THUMB_W_PX, QUEUE_THUMB_H_PX), video_size=size)
            except Exception:  # pragma: no cover - an unreadable file is a plate, never a broken row
                return None

        panels = [self.page_handles.queue.renderQueueListWidget]
        page = self._general_settings_page()
        if page is not None:
            panels.append(page.infoQueueList)
            page.infoQueuePin.clicked.connect(self._show_render_queue_tab)
        for panel in panels:
            panel.set_row_painter(paint)
            panel.set_row_tooltip_provider(tip)
            panel.set_thumb_provider(thumb_provider)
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

        User (2026-12-02): *"при запуске очереди открывать вкладку очереди рендера автоматически"*. The decision lives
        here and is called from the ONE place a render starts (`run`), so the three cases the user separated stay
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

        The tab's list is written by the store's view (`QueueView` applies the rows the model publishes); the compact
        card is a second VIEW of that same model, so it mirrors the model's rows rather than reading the tab's painted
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

    def _refresh_pane_after_queue_change(self) -> None:
        """Re-read the row-backed preview facts and push the pane ONCE, outside the job's clock.

        The 100 ms tick that normally pushes them ends with its job (`startGUIUpdate` is called by the render), so a
        queue change made while nothing renders would otherwise reach the list and stop there: "Put back to work"
        moved a failed row to `pending` while the pane kept the failed sentence (measured 2026-12-12, the user's
        report). One push here is the same read the tick makes, made on demand.
        """
        push = getattr(self, "_push_preview_state", None)
        if callable(push):
            push()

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

        tab_table = self.page_handles.queue.renderQueueListWidget
        # The pane's COMPACT card is the same table class and the same rows. It used to be wired only for the painter,
        # the tooltip and the thumbnail, so its "..." and its right-click emitted into nothing - the one FUNCTIONAL
        # difference the compact card had from the tab (measured 2026-12-04). One menu implementation, two hosts.
        sources = [tab_table]
        page = self._general_settings_page()
        if page is not None and getattr(page, "infoQueueList", None) is not None:
            sources.append(page.infoQueueList)

        def _menu_subject_rows(queue, target_row):
            """The rows a menu action addresses: the "..." row when it named one, else the selection."""
            if target_row is None:
                return list(queue.selectedRows())
            try:
                index = int(target_row)
            except (TypeError, ValueError):
                return []
            items = queue.getQueue()
            return [index] if 0 <= index < len(items) else []

        def _run_on_target(table, target_row, action, *, restore_selection: bool = False):
            """Run a selection-based queue command on `target_row` without leaving the selection/current moved.

            The queue's command API is selection-based (the right-click contract). A "..." menu names one row without
            selecting it, so the target is selected for the command's duration; read-only/status actions restore the
            person's selection and cursor afterwards, while remove/move keep whatever selection the model publishes.
            """
            if target_row is None or table is None:
                return action()
            try:
                previous_selection = list(table.selectedRows())
                previous_current = int(table.currentRow()) if hasattr(table, "currentRow") else None
            except Exception:
                return action()
            try:
                setter = getattr(table, "setSelectedRows", None)
                if callable(setter):
                    setter([int(target_row)])
                result = action()
            finally:
                if restore_selection:
                    try:
                        table.setSelectedRows(previous_selection)
                        if previous_current is not None and hasattr(table, "currentRow"):
                            if int(table.currentRow()) != previous_current:
                                table.setCurrentRow(previous_current)
                    except Exception:
                        pass
            return result

        def on_action(action_id: str, target_row=None, _data=None) -> None:
            queue = self.parent.renderQueue
            table = getattr(getattr(getattr(self, "page_handles", None), "queue", None),
                            "renderQueueListWidget", None)
            keep_selection = action_id in ("queue.pause", "queue.cancel", "queue.requeue", "queue.properties")
            if action_id == "queue.remove":
                _run_on_target(table, target_row, queue.removeSelected)
            elif action_id == "queue.up":
                _run_on_target(table, target_row, lambda: queue.moveSelected("up"))
            elif action_id == "queue.down":
                _run_on_target(table, target_row, lambda: queue.moveSelected("down"))
            elif action_id == "queue.properties":
                self.openQueueProperties(row=target_row)
            elif action_id == "queue.pause":
                # The SAME pause the transport's play button performs, not a second mechanism: one state machine
                # (`_render_state`) serves both, so the glyph, the status line and the shmbuf cannot disagree.
                if getattr(self, "_render_state", "idle") == "paused":
                    self.resumeRender()
                else:
                    self.pauseRender()
            elif action_id == "queue.cancel":
                # Cancel STOPS the job and KEEPS the row (measured 2026-12-03). It used to delete a pending row and let a running one end as `done`; neither could be
                # rendered again. The model marks the rows cancelled, and a killed process keeps that status.
                was_rendering = queue_job_status(self.parent.renderQueue, row=target_row) == "rendering"
                _run_on_target(table, target_row, queue.cancel_selected, restore_selection=keep_selection)
                if was_rendering:
                    # A running job is stopped where it runs: the kill the transport's cross does.
                    self.killRenderProcess()
            elif action_id == "queue.requeue":
                _run_on_target(table, target_row, queue.requeue_selected, restore_selection=keep_selection)
            # A menu action mutates the model directly (the tab's list is refreshed by the model itself), so this is
            # the GUI-thread point where the pane's compact card catches up at once instead of on the next tick.
            self.refreshQueueRows()
            self._refresh_pane_after_queue_change()

        def show_menu(widget, point) -> None:
            # A SECOND PRESS ON THE SAME ROW'S "..." CLOSES THE MENU IT OPENED (measured 2026-12-04). The menu is an
            # in-window surface (`popup_at`, not `exec`), so a press on the button reaches the button while the menu
            # is up: without this, every press opened a fresh menu and the button could never dismiss its own.
            opened = getattr(self, "_queue_menu", None)
            requested_row = getattr(widget, "_last_queue_menu_row", None)
            # THE PRESS THAT DISMISSED IT IS THE SAME GESTURE (see `_QueueMenuPressGuard`). The toolkit hides the
            # menu on the PRESS, so by this release-time handler `isVisible()` is already False; the guard saw that
            # press on the opener's "..." and this request is its click. Close it (already closed) and build nothing.
            if (getattr(self, "_queue_menu_toggle_press", False)
                    and requested_row is not None
                    and requested_row == getattr(self, "_queue_menu_row", None)):
                self._queue_menu_toggle_press = False
                try:
                    if opened is not None:
                        opened.close()
                except RuntimeError:      # pragma: no cover - already gone
                    pass
                return
            # Any other request is a fresh open: a marker left by a gesture that ended away from the kebab cannot
            # survive into it (see the guard's docstring).
            self._queue_menu_toggle_press = False
            try:
                still_open = opened is not None and opened.isVisible()
            except RuntimeError:          # the popup surface was destroyed with its hide
                still_open = False
            if (still_open and requested_row is not None
                    and requested_row == getattr(self, "_queue_menu_row", None)):
                try:
                    opened.close()
                except RuntimeError:      # pragma: no cover - already gone
                    pass
                return
            # A FRESH menu per request: the toolkit's popup surface destroys itself when it hides, so reusing one
            # instance raised "Internal C++ object (ContextMenu) already deleted" on the second right-click (measured).
            # NO `surface="popup"`: this was the app's only Qt.Popup, and the reference host's investigation of exactly
            # this symptom ends with one line - "a Qt.Popup whose QWidget parent is the top-level window breaks the
            # window's compositing on this Wayland/XWayland+NVIDIA stack: in-window translucent surfaces (toasts) render
            # opaque black, existing QRhiWidgets slow down" (the sibling app docs/dev/investigations/
            # inv-2026-10-06-ql-rhi-menu-first.md, Root cause RESOLVED). The toolkit's default surface is the in-window
            # one, which is what every other menu in that app uses; the popup mode is opt-in and we opted in by accident.
            # Parented to a CONTENT widget that spans the preview - never to the window. Two facts decide this:
            # * the in-window surface clips at its parent, so a menu owned by the 500 px column can never open to the
            #   right over the preview (measured 2026-12-02);
            # * a menu whose QWidget parent is the top-level window BREAKS this stack's compositing - framework
            #   investigation `inv-2026-10-06-ql-rhi-menu-first` records the one-frame flash on the first open
            #   (OBS-blind), in-window translucent surfaces going opaque and QRhi canvases slowing down; its fix was
            #   to parent the menu to the CARD instead of `card.window()`, and every other menu in this app family
            #   parents to a content widget. That is also why the user's symptom is invisible in an OBS capture.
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
            # The "..." menu is addressed to the row that asked (the selection/current row are untouched); a
            # right-click menu (requested_row None) keeps the selection-based subject it always had.
            subject_row = requested_row
            menu = ContextMenu(host or widget,
                               entries=queue_menu_entries(self.parent.renderQueue,
                                                          getattr(self, "_render_state", "idle"),
                                                          row=subject_row),
                               on_triggered=(lambda action_id, _data=None, _row=subject_row:
                                             on_action(action_id, _row, _data)))
            # `on_triggered` is constructor state (the toolkit keeps it as `_on_triggered`), so it is passed here and
            # not assigned afterwards - an attribute set after construction would never fire.
            self._queue_menu = menu
            self._queue_menu_row = requested_row
            # WHICH WIDGET OPENED IT: the press guard has to tell "this menu's own \"...\"" from a press anywhere
            # else, and the region rect lives on the ROW (the card and the tab hand the same row class to the menu).
            # The ROW THAT ASKED is the truth, not `row_widget(widget, row)`: the signal is emitted on the MODEL's list
            # for both hosts, so resolving by index names the TAB's row while the press was on the CARD's (owner,
            # 2026-12-07 - the card's "..." could not close its menu; the sibling app keys its menu by source widget).
            self._queue_menu_row_widget = (getattr(widget, "_last_queue_menu_anchor", None)
                                           or queue_menu_row_widget(widget, requested_row))
            # A NAME for the probe: the menu sets WA_TransparentForMouseEvents on its surface (its rows take the
            # clicks), so `probe_at` cannot see it and every live check of its geometry would be a guess from a
            # screenshot. `state:queueMenu` answers its class, size and parent live instead.
            menu.setObjectName("queueMenu")
            menu.popup_at(widget.mapToGlobal(point))
            # AFTER the popup: a re-install makes this the newest application filter, and Qt calls the newest first -
            # so the guard reads the press BEFORE the toolkit's flyout manager dismisses the menu (see its docstring).
            arm_queue_menu_press_guard(self)

        for source in sources:
            source.customContextMenuRequested.connect(lambda point, w=source: show_menu(w, point))

    def openQueueProperties(self, row=None) -> None:
        """Open the Properties window for `row` (a "..." menu subject) or the queue's first selected row.

        The probe runs at open time, on this thread, reading the file (see `queue_properties`): it is two short
        subprocesses with hard timeouts, not a render, so the window can wait for it. A locked queue is fine - this
        path mutates nothing.
        """
        target = queue_properties_target(self.parent.renderQueue, row=row)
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
        # The General page's `retranslate` calls this optional hook so model labels follow a language switch.
        self._register_model_retranslate_hook()
        # connect file select buttons
        self.page_handles.general.addToRenderQueueButton.clicked.connect(self.parent.addToRenderQueue)
        self._install_queue_view()
        self.installQueueMenu()
        self.installQueueRows()
        # The pane no longer follows the inner tab: ownership is the queue item's own state (see
        # `QueuePaneController.owns`), and a tab switch neither captures nor pauses it. The queue tab's index is
        # still resolved by identity - for the programmatic jump to the tab (`select_render_queue_tab`), so
        # inserting a tab cannot make that jump land on the wrong page.
        self._queue_tab_index = self.page_handles.proc.processSettingsContainer.indexOf(
            self.page_handles.proc.renderQueueTab)
        # A click on a queue row selects it (`TextListWidget`'s own single-click behaviour) and the pane follows.
        self.page_handles.queue.renderQueueListWidget.currentRowChanged.connect(self._on_queue_row_changed)
        self.page_handles.general.inputFileSelectButton.clicked.connect(self.parent.openInputFile)
        self.page_handles.general.batchSelectButton.clicked.connect(self.parent.openBatchFiles)
        self.page_handles.general.inputFileText.textChanged.connect(self.parent.loadVideo)
        # A clip loaded anew ends the finished job's card too (measured 2026-12-02): they describe the PREVIOUS file, and the pane's own `set_video_info` reset would be re-stated
        # by this glue on the next tick. This is the GUI thread and the event that means "another file".
        self.page_handles.general.inputFileText.textChanged.connect(self._on_input_file_changed)
        self.page_handles.general.outputFileSelectButton.clicked.connect(self.parent.openOutputFolder)
        self.page_handles.general.openOutputFolderButton.clicked.connect(self.openOutputFolderInExplorer)
        # One press handler for the transport (play / pause / resume): it dispatches on `_render_state`, so the button
        # never has to be re-connected when the job changes state (measured 2026-11-24).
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
        # A user's stage-card model choice is saved immediately as its raw English label: a restart or a repopulated
        # catalogue then restores it even when Apply is never pressed and no render is started.
        for attr, key in STAGE_MODEL_COMBO_KEYS:
            combo = getattr(self.page_handles.general, attr, None)
            if combo is not None:
                combo.currentIndexChanged.connect(
                    lambda *_args, _combo=combo, _key=key: self._persist_stage_model(_combo, _key)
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
        # The import row lives in the upscale card (`src/ui/pages/general_settings.py`), so its two buttons are this
        # page's to connect: the same dialog the Download page used, then the catalogue is re-read instead of asking
        # for a restart.
        self.page_handles.general.selectPytorchCustomModel.clicked.connect(
            lambda: self._importCustomModel("pytorch")
        )
        self.page_handles.general.selectNCNNCustomModel.clicked.connect(
            lambda: self._importCustomModel("ncnn")
        )
        # No width is driven from the encoder command's text: the field belongs to its row and scrolls its own text
        # (`src/ui/pages/encoder_options.py`). Sizing it to `fontMetrics().horizontalAdvance(text)` gave it a ~900 px width in a
        # ~480 px column, so it was painted outside the page and over the preview pane (measured 2026-11-24).
        # connect up pausing
        self._set_render_controls("idle")
        self.page_handles.proc.killRenderButton.clicked.connect(self.killRenderProcess)
        # ONE transport (phase 5b-6): the pane's hidden pause button is GONE - construction, handle and `toggled`
        # connection - so a press can only reach the state machine through the bar's PLAY_PAUSE
        # (`PreviewController` -> the backend -> `PreviewHost.set_paused`). `_on_preview_pause_toggled` stays as the
        # page's named entry (the backends call it) but it is now a delegator to that one writer.
        # The transport (plan-rve-preview-controls-frame-path-2026-11-25, layout E): the floating tools over the
        # picture and the transport in the letterbox replace the painted strip and the page's one pause button.
        self._install_preview_controls()
        self._sync_preview_transport()

    #: Which render button each state leaves USABLE. Visibility never changes (measured 2026-11-24) - hiding a button made the row either re-flow at the press or
    #: reserve its box as an empty gap, and a disabled button avoids both while still reading as unavailable.
    RENDER_CONTROLS = {
        "idle": {"transport": True, "kill": False},
        "running": {"transport": True, "kill": True},
        "paused": {"transport": True, "kill": True},
    }

    def _set_render_controls(self, state: str) -> None:
        """Apply `state`: the transport stays usable and its glyph follows, the cancel follows the job.

        One button carries play, pause and resume (measured 2026-11-24). Checked means "a job is running", i.e. the pause glyph; the press is dispatched by `_render_state`, not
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
        packet` - which is what the user saw cut off in the first live proof (2026-11-27).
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
        # The X is ABSOLUTE (measured 2026-12-09): it cancels this job AND stops the pass, so the next row does not start
        # on a queue whose person just said stop. The latch is set first: the worker reads it the moment this job's
        # process ends, before it would take the next row.
        self._pass_cancelled = True
        try:  # kills  render process if necessary
            self.userKilled = True
            self.renderProcess.terminate()
        except AttributeError:
            log("No render process!")

    def pauseRender(self):
        # ABSOLUTE PAUSE (measured 2026-12-09): the whole inference stops - the running job through the backend's paused
        # flag, and the QUEUE through this latch, so the next row does not start while the person holds it.
        self._pass_paused = True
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
        self._pass_paused = False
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

        The contract is pinned by `tests/test_preview_state_tick.py::test_the_tick_body_runs_on_the_gui_thread`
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


    def questionToOverride(self):
        from src.ui.dialogs.toolkit_dialogs import confirm
        from ..text import i18n

        return confirm(self.parent, i18n.tr(_OVERWRITE_QUESTION_KEY))

    def askForOverwrite(self, outputPath):
        """The person's path: ask the modal when the output exists, and stop the render when they say no.

        The question is `would_ask_for_overwrite`'s subject - the same predicate a control verb asks instead of
        opening this modal (`capture_server.start_render_job`). Asking the predicate here is what makes the two
        answers agree by construction rather than by two copies of `os.path.isfile`.

        A "No" does NOTHING: the question is asked before any state change (the window asks first, `run` asks first
        for a direct caller), so the old `onRenderCompletion()` + `guiChangesOnRenderCompletion()` pair - which existed
        to undo the page lock and the transport's "running" that had already been applied - has no work left (measured 2026-11-28).
        """
        if would_ask_for_overwrite(outputPath):
            self.isOverwrite = self.questionToOverride()
            return bool(self.isOverwrite)
        return True

    def checkForOverwrite(self, renderQueue: RenderQueue):
        """One answer per pass, derived from the rows THIS pass will actually write.

        The question belongs where the output path is decided - the queue add - and that is where
        `MainWindow.addToRenderQueue` asks it now (reported 2026-12-08: the notice arrived when the render was started,
        long after the row was queued, so the answer could not change the thing it was about). A row approved there
        carries `overwrite_approved` and is skipped here. This pass stays for the rows that were never asked: restored
        or programmatically queued ones, and a file created after the add.

        TWO FACTS USED TO DISAGREE: the row remembers `overwrite_approved`, while the command reads `isOverwrite`, a
        page flag that only `askForOverwrite` ever set. A retry after a failed attempt therefore wrote its command with
        no `--overwrite` over the partial file its own attempt had left, the backend refused it ("Output file already
        exists!", raised before the first frame) and - because the backend's top-level handler exits 1 without printing
        - the person saw "Rendering failed: the backend exited with code 1" with no reason anywhere (measured
        2026-12-11). So the pass answer is re-derived here from the rows it will run: a row already approved approves
        the pass, an unasked one is asked, and only an answer the person actually GAVE is remembered on the row.
        Rows this pass will not run (done, failed, cancelled) approve nothing - a start cannot be blocked by the
        partial output of a row it is not going to touch.
        """
        # Per pass, not per page: the answer of an earlier pass cannot leak into this one's command.
        self.isOverwrite = False
        for renderOptions in renderQueue.getQueue():
            state = getattr(renderOptions, "state", None)
            if str(getattr(state, "status", "pending") or "pending") != "pending":
                continue
            existing = would_ask_for_overwrite(getattr(renderOptions, "outputPath", ""))
            if getattr(renderOptions, "overwrite_approved", False):
                if existing:
                    self.isOverwrite = True          # the answer that row already carries is this pass's answer
                continue
            if not self.askForOverwrite(renderOptions.outputPath):
                # A "No" stops the start BEFORE anything moves; the flag goes back to what it was, never to "yes".
                self.isOverwrite = False
                return False
            if existing:
                # This pass was given the answer for THIS row's file: the command must carry it, and the row remembers
                # it so a later attempt does not ask again.
                self.isOverwrite = True
                renderOptions.overwrite_approved = True
        return True

    def run(
        self,
        renderQueue: RenderQueue,
        *,
        confirm_overwrite: bool = True,
    ):
        """Run the queue. `confirm_overwrite=False` means the caller already asked the person.

        The body - and the ORDER of its calls, the question first, then the tab, then the card, the block, the hold
        and the worker - moved to `preview/render_job.py::RenderJobController.start` (phase 5b-4). The page keeps the
        name because `renderPreview`, the window and the tests call it here.

        The preview stops the start performs (`_stop_preview_playback`, `_stop_live_tail`) run in their non-blocking
        form here: a decoder or tail still decoding a 4K frame must not park the GUI behind `QThread.wait()`. The
        completion/shutdown paths keep the joining form.
        """
        self._preview_stops_async = True
        try:
            self._ensure_job().start(renderQueue, confirm_overwrite=confirm_overwrite)
        finally:
            self._preview_stops_async = False

    def startDiscordRPC(self):
        """Show the app in Discord off the GUI thread: presence/network probes can block for seconds.

        The call used to run inside the render start on the GUI thread; a stalled DNS lookup or IPC connect froze the
        whole window right after Start. Presence is optional and its failure is already swallowed, so a daemon thread
        is the right owner - the render start stays immediate.
        """
        if self.settings.settings["discord_rich_presence"] == "True":
            try:
                rpc = DiscordRPC()
                self.discordRPC = rpc
                import threading

                threading.Thread(target=rpc.start_discordRPC, name="rve-discord-rpc", daemon=True).start()
            except Exception:
                pass

    def createPausedSharedMemory(self):
        """The one-byte paused flag the backend polls - created here, removed by `closePausedSharedMemory`.

        `track=False` on purpose. With the default the segment is registered with `multiprocessing`'s resource tracker,
        whose at-exit sweep then prints two warnings the user saw on quit (2026-11-22): "1 leaked shared_memory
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
        """The box the picture is composed in: the pane's device pixels at FIT, the PICTURE's own size at a zoom.

        The writer fits every frame into this box with the aspect kept (`DisplayStager.fit_box`), so a box the size of
        the pane hands the pane a picture that is ALREADY fitted - and then a zoom only magnifies that fitted texture:
        the quad grows, the pixels do not, and 1:1 equals Fit by construction (measured 2026-12-10: `draw …`
        `pic=1570x1178 zoom=7.077` for a 2880x2160 render in a 1570x1286 pane). A zoom is an inspection of the FILE's
        pixels, so at a zoom the box is the picture's own resolution and the renderer composes nothing away.

        Device pixels are cheap to read here (one `QWidget` call on the GUI thread) and they are what makes the fitted
        picture sharp instead of a scaled constant.
        """
        if self._pane_wants_full_pixels():
            own = self._pane_picture_size()
            if own is not None:
                return own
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

    def _pane_wants_full_pixels(self) -> bool:
        """Whether the view is a ZOOM (not the fitted one), i.e. the person is inspecting real pixels.

        Read from the pane's own flag (the host's copy can be a tick behind the wheel): `zoom_is_fit()` is the same
        answer the state mirrors, read where the gesture lands. A page whose pane has no view (a harness double) is
        fitted - the fitted picture is the default, and a wrong "zoom" would cost a full-resolution composition for
        nothing.
        """
        pane = getattr(getattr(self.page_handles, "proc", None), "previewLabel", None)
        ask = getattr(pane, "zoom_is_fit", None)
        if not callable(ask):
            return False
        try:
            return not bool(ask())
        except Exception:  # pragma: no cover - a pane whose flag raises is treated as fitted
            return False

    @staticmethod
    def _size_from_output_name(path: str) -> tuple[int, int] | None:
        """The ``WxH`` the output's own name states, or None when it states none.

        `output_path.derived` builds the name as ``…_<fps>fps_<width>x<height>…``, so the size in the name is the one
        the app itself tells the user the result has. It is the honest source for "how big is this picture": the
        options' `modelScale` is a claim about the MODEL, and it disagreed with the name and with the model's own file
        (measured 2026-12-10: a 2x model, a 2880x2160 output name, `modelScale` 4).
        """
        import os as _os
        import re as _re

        match = _re.search(r"(?<!\d)(\d{3,5})x(\d{3,5})(?!\d)", _os.path.basename(str(path or "")))
        if match is None:
            return None
        width, height = int(match.group(1)), int(match.group(2))
        if width < 16 or height < 16:
            return None
        return width - (width & 1), height - (height & 1)

    def _pane_picture_size(self) -> tuple[int, int] | None:
        """The size of the picture on the pane AT ITS OWN RESOLUTION: the job's file, not the box it was fitted into.

        The pane's `_image_size()` answers the picture it HOLDS, and that picture is the one composed for it - asking it
        for the truth is how "1:1 equals fit" stayed invisible. The job knows the file's pixel size (`videoWidth` x
        `videoHeight`) and, when the pane shows the RESULT, the model's scale multiplies it. `None` when no job can be
        named: the caller then keeps the pane's own box.
        """
        job = None
        wanted = str(getattr(self, "_queue_pane_input", "") or "")
        if self._queue_owns_pane() and wanted:
            for candidate in self._queue_jobs() or ():
                if str(getattr(candidate, "inputFile", "") or "") == wanted:
                    job = candidate
                    break
        if job is None:
            job = getattr(self, "currentRenderOptions", None)
        if job is None:
            return None
        # A RESULT is the source times the model's scale; the pane shows the SOURCE itself when the item has no output
        # (that is the source-preview rule), and then its own pixels are the file's.
        shows_result = bool(str(getattr(self, "_queue_pane_output", "") or "")) or (
            not self._queue_owns_pane() or self._queue_item_is_the_job())
        # A RESULT'S SIZE IS IN ITS OWN NAME: `output_path.derived` writes the real result size into the file name
        # (`…_24.0fps_2880x2160_(19).mkv`), so the number a person reads in the output field is the number this box
        # must use. The options' `modelScale` is a claim about the MODEL, and it disagreed with both the name and the
        # model's own file (a 2x model reported as 4 made the box 5760x4320 for a 2880x2160 output - measured
        # 2026-12-10).
        named = self._size_from_output_name(str(getattr(job, "outputPath", "") or ""))
        if shows_result and named is not None:
            return named
        try:
            width = int(getattr(job, "videoWidth", 0) or 0)
            height = int(getattr(job, "videoHeight", 0) or 0)
            applied = getattr(job, "overrideUpscaleScale", None)
            scale = max(1, int(applied if applied else (getattr(job, "modelScale", 1) or 1)))
        except (TypeError, ValueError):
            return None
        if width <= 0 or height <= 0:
            return None
        if shows_result:
            width, height = width * scale, height * scale
        # A deliberate ceiling: a zoom may ask for the file's pixels, not for an arbitrary poster.
        width = min(max(2, width), 8192)
        height = min(max(2, height), 8192)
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
        # A ZOOM asks for the file's own pixels (see `_pane_display_box`), so the reservation follows it: the screen's
        # ceiling existed so a 400 px pane would not reserve a 4K pair - a person zooming into a 4K picture is exactly
        # the case that reservation is for.
        own = self._pane_picture_size() if self._pane_wants_full_pixels() else None
        if own is not None:
            width = max(width, int(own[0]))
            height = max(height, int(own[1]))
        width = min(width, 4096)
        height = min(height, 4096)
        return max(2, width) & ~1, max(2, height) & ~1

    def _prepare_display_state(self) -> None:
        """Allocate the pane's frame block (and the seek block) before the backend starts - GUI thread only.

        The GUI is the user: the renderer attaches to this name and never creates it, so a render started without a
        window (or after it closed) pays nothing. One block per render pass; `_close_display_state` releases it.
        """
        self._close_display_state()
        # The block is allocated for a MAXIMUM and the pane announces its real box through the record; a resize inside
        # the maximum then needs no reallocation (see `_display_allocation_box`). The allocation, the chain over it
        # and the announced box belong to the bridge now (their comments moved with the bodies).
        box = self._display_allocation_box()
        # A new pass starts at generation 0 of a fresh record, whatever the last render left in the readouts.
        self._status_generation = None
        # Phase 4b2: the compare's own block is GONE. The pair's publication carries the original half beside the
        # result (`_publish_display`), so `sbs`/`split` no longer attach a second segment or pay a second read; a
        # picture the pair did not carry is supplied by the decoder like any other miss.
        # The block, the chain over it and the announced box are the bridge's facts; their bodies and comments
        # moved to `preview/display_bridge.py::prepare`. The strip is still wired here: it is the host's surface.
        self._display_bridge.prepare(
            box,
            pane_box=self._pane_display_box(),
            on_picture=self._on_display_frame,
            wire_strip=self._wire_preview_strip,
            reader_factory=DisplayReader,
        )
        # An export's feed renders any frame on demand, so the strip may seek the whole timeline instead of only the
        # produced band (measured live, 2026-11-24: a 30 % drag during a 7.5 %-produced export did nothing). Nothing is
        # pushed to the pane: the reach is derived from the user on the next state push (`_preview_seek_ceiling`).

    def _close_display_state(self) -> None:
        """Release the frame, seek and announced-box blocks; safe twice, and safe when nothing was prepared."""
        # The frame, seek and announced-box blocks are the bridge's; `close` is safe twice and releases them in the
        # same order as before. Their comments moved with the body.
        self._display_bridge.close()
        # Whoever owns the pane next (a tail, a finished file) decides its own reach: the feed's ceiling must not
        # outlive the feed, or a live tail would accept seeks into frames nobody has written. That reach is derived
        # from the user on the next state push (`_preview_seek_ceiling`), not pushed to the pane.

    def _display_pane_shown(self) -> bool:
        """Whether the pane is on screen - the one WIDGET read that is not the user's.

        `owner.may_want` is "the transport wants a frame"; this is "somebody is there to see it". The two are ANDed
        where the request byte is written (`_update_display_wanted`, `_tick_display`): a hidden pane must cost the
        renderer nothing, and a widget call may not live in a Qt-free decision.
        """
        pane = getattr(getattr(getattr(self, "page_handles", None), "proc", None), "previewLabel", None)
        try:
            return bool(pane.isVisible())
        except Exception:
            return True


    def _end_pan(self) -> None:
        """End a gesture on the pane when the page ends what it was showing. Logic: `_end_pane_pan`."""
        _end_pane_pan(self)

    def _display_chain(self):
        """The object that carries the picture and the seek request: the feed when there is one, else the reader.

        Both answer the same calls (`attached`, `set_wanted`, `poll`, `status`), which is why one expression is enough:
        the feed composes the reader, and a tab wired by hand (a test stub) has the reader alone. The bridge owns the
        choice now; this name stays for the status reader and the seek use case.
        """
        return _bridge_for(self).chain()

    def _update_display_wanted(self) -> None:
        """Re-assert the request byte after anything that changes the answer (pause, job start, page hide).

        The answer is the user's (`may_want`: paints, the transport is not holding, a render is alive) ANDed with the
        one widget fact it may not carry (the pane is on screen).
        """
        # The answer stays the user's ANDed with the one widget fact; the engine is asked through the ONE writer.
        # Refresh the gesture FIRST: a pan withdraws `may_want` just like a pause, and the renderer must be told now.
        _mirror_pane_panning(self)
        self._write_display_wanted(_owner_of(self).may_want and self._display_pane_shown())

    def _write_display_wanted(self, wanted: bool) -> None:
        """THE one writer of the renderer's request byte (wave W4c2, B.6).

        The page's desire is an event and the ENGINE answers the byte (`PreviewHost.wanted`): a pane nobody may paint
        - a clear, an empty queue field - wants nothing even when the user read still says otherwise, and the
        renderer's staging stops there instead of waiting for an owner read that will never withdraw it. A page with
        no engine writes what it asked for, which is the behaviour every hand-built harness had.
        """
        applied = bool(wanted)
        if getattr(self, "_shadow", None) is not None:
            applied = bool(self._ensure_host().wanted(bool(wanted)))
        self._display_bridge.set_wanted(applied)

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
            self.eta_seconds = float(eta)
            self.eta = format_eta(eta)
        else:
            self.eta_seconds = None
        # The reuse gate's counters travel with the same record: the running log line states them, and the log has
        # no other source for "how many frames were reused so far" (the backend's periodic `reuse:` line is filtered
        # out of the pane as telemetry). A record from a gate-less run carries 0/0, which the line reads as "no
        # reuse figure yet" rather than "0 of 0 frames".
        processed = status.get("processed")
        if isinstance(processed, int) and processed >= 0:
            self.processed_frames = processed
        reused = status.get("reused")
        if isinstance(reused, int) and reused >= 0:
            self.reused_frames = reused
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
        # The writer and its last announced box belong to the bridge; the page still owns the widget read.
        self._display_bridge.announce_box(self._pane_display_box())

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
        """The PICTURE path's own clock: the export's feed and the compare's standing original.

        It doubles as the GUI loop's own lag probe: this is a `PICTURE_TICK_MS` timer, so how late it actually fired
        IS how long the loop was busy. A paint interval cannot tell the two apart, and that ambiguity is exactly what
        the pan review of 2026-12-04 refused to accept as "the GPU".
        """
        import time as _time

        now = _time.monotonic()
        previous = getattr(self, "_picture_tick_at", None)
        if previous is not None:
            lateness = (now - previous) * 1000.0 - float(self.PICTURE_TICK_MS)
            if lateness >= 0.0:
                telemetry.note_loop_lag(lateness)
        self._picture_tick_at = now
        self._tick_display()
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
        # Single mode has no second half; the fill stands down (`supply.compare_fill`), so a per-second line here said
        # "asks=0" for a whole run and read as a broken supply (live log 2026-12-14). The report belongs to a compare.
        if not self._compare_mode_active():
            return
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
                        held_decoder=by_origin.get("decoder", 0),
                        playhead=ph, held_newest=newest, target=stats.get("target"), span=stats.get("span"))
        stats["asks"] = 0
        stats["arrivals"] = 0

    def _compare_fill_note_arrival(self) -> None:
        """Count one decoder picture that came back. Logic: `preview/compare.py::note_arrival` (phase 5b-5)."""
        self._ensure_compare().note_arrival()

    def _drain_register_trace(self, register) -> None:
        """Log the register's level-2 trace (offers, evictions) through the pane's telemetry.

        The register is Qt-free and records strings; this is the only place they become log lines. Without it a missing
        key at the lookup instant is unattributable: the decoder's offers are logged (`compare put`), the source feed's
        are not, and an eviction says nothing at all (2026-11-27).
        """
        try:
            from ...preview.transport import telemetry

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
        bridge = self._display_bridge
        if not bridge.installed():
            return
        # The pane's gesture is a page input, mirrored before the user answers: the renderer's want must fall on the
        # first tick of a pan, not when a frame next happens to arrive.
        _mirror_pane_panning(self)
        wanted = _owner_of(self).may_want and self._display_pane_shown()
        if not wanted:
            # The user withdrew the request (a hold, a hidden pane, or a pan). Tell the reader through the ONE route,
            # otherwise the renderer keeps paying for full-size pictures nobody shows. The loan renewal below is the
            # only exception: it re-asks the frame a held pane stands on, and never touches `wanted` itself.
            self._write_display_wanted(False)
            # A held start whose FIRST write never went out (the reader was not attached yet right after `Popen`)
            # has `pending` False, so the user answers `may_want` False - but the loan is exactly the request that
            # has to be written. The renewal asks at most three times and sets the chain's own wanted byte when it
            # succeeds; until then there is nothing to poll.
            bridge._renew_start_loan()
            return
        self._write_display_wanted(wanted)
        # The held pane's one-frame loan is re-asked here while nothing answers it: the ask written at the start of a
        # render is the renderer's baseline (see `_renew_start_loan`), and without the retry the pane stays empty.
        bridge._renew_start_loan()
        bridge.poll()           # the feed emits `picture_changed` only when the sequence moved

    def _on_display_frame(self, image=None) -> None:
        """The renderer's composited frame for the pane (one picture, one painter).

        The picture, its identity and the gates that decide whether it may be shown belong to the display bridge
        now (`preview/display_bridge.py::present`). The page keeps this name - the feed's signal and the harness call
        it by name - and the page-side work around a committed picture (`_display_commit`): the sink's shadow note,
        the compare's pair, the press settlement, the session and the strip. One refusal, one shadow note; one
        committed picture, one paint path.

        `image` is passed only by a caller that already holds the picture (a test's stub reader emitting its own
        signal); the feed's `picture_changed` carries nothing, so the bridge reads the picture and its identity from
        the feed it owns.
        """
        # A PAN RUNS ALONE - but the decision belongs to `owner_of` and the refusal to the sink, not to this host:
        # mirroring the gesture before the bridge makes `may_paint`/`may_want` answer it, and the sink writes the ONE
        # `sink drop why=panning` line. There is no host-side early return and no second counter here any more.
        _mirror_pane_panning(self)
        bridge = getattr(self, "_display_bridge", None)
        if bridge is None:
            # A hand-built harness tab has plain fields instead of a bridge; give the same rules a view over them.
            bridge = _bridge_for(self)
            self._display_bridge = bridge
            bridge._commit_fn = lambda source, moment, picture: _display_commit(self, source, moment, picture)
        verdict = bridge.present(image)
        if verdict is None:
            return                      # no picture arrived: no FrameArrived for the shadow either
        if bridge._refused_stream:
            # The press's note is the page's (transport state), not the bridge's; the page writes it once per press.
            _note_stream_refusal(self, bridge)
        # 3f STEP 2/4: NO second observation here. The engine already applied this picture inside `present` (the
        # adopted decision), so observing it again would move the same fact twice - the second time with the loan
        # already paid, which reads as `engine=refuse page=admit why=paused` for a frame that just painted.

    def _seek_fast_frame(self, path: str, seconds: float, source: str) -> bool:
        """Answer a PAUSED press from ffmpeg's own seek, off the GUI thread (see `video/fast_seek.py`).

        A decoder's seek walks from the nearest keyframe; on the user's own 4K output that is 2.4-3.2 s per press,
        against 0.3-0.75 s for ffmpeg's `-ss` on the same moments. The picture is painted through the page's ONE
        result funnel, so the sink's source gate and the frame's epoch still decide whether it may be shown.
        """
        pane = self.pane()
        if pane is None or not path:
            return False
        from PySide6.QtCore import QThreadPool, QRunnable, QTimer

        from ...preview.transport import fast_seek

        box = self._pane_display_box()
        # The picture's aspect comes from the FILE being shown: the render's options for the finished file, the JOB's
        # own options for a queue item (a row may target another resolution than the one currently in the form).
        options = getattr(self, "currentRenderOptions", None)
        if source == QUEUE_SOURCE:
            for job in self._queue_jobs():
                if str(getattr(job, "outputPath", "") or "") == str(path):
                    options = job
                    break
        # The one-shot still must be the SAME PICTURE SIZE as the decoder frame the pane already holds. A finished
        # result is decoded at its native pixels (the queue/file decoders use `max_size=None`), and at a zoom the
        # view draws at the file's own pixel scale (`_result_scale` is `zoom`, not the fit scale): a poster-capped
        # 960px still therefore paints a frame at a huge zoom-out until the native decoder frame arrives one frame
        # later (measured 2026-12-26 on a finished 2880x2160 render: first paint `pic=960x720`, next full-size).
        # The output's own filename carries the real result size; fall back to the item's current picture size.
        named = self._size_from_output_name(str(path))
        own = named or self._pane_picture_size()
        if own is not None:
            video_size = (int(own[0]), int(own[1]))
        else:
            video_size = (int(getattr(options, "videoWidth", 0) or 0),
                          int(getattr(options, "videoHeight", 0) or 0))
        cap = fast_seek.CAP_PX
        if self._pane_wants_full_pixels():
            # A zoomed view inspects the picture's own pixels: lift the poster cap to the box/file size. At Fit the
            # poster cap is fine because both sizes are fitted into the same rect (the still never looks smaller).
            cap = max(fast_seek.CAP_PX, int(box[0]), int(box[1]), int(video_size[0]), int(video_size[1]))
        moment = float(seconds)
        generation = int(getattr(self, "_result_generation", 0))
        # The press's own line: a still that arrives by another road must be attributable to that road in the log, or
        # a reader cannot tell a one-shot from the decoder's walk (2026-11-24: "write what is shown, and from where").
        telemetry.event("seek one-shot", route=source, seconds=f"{moment:.3f}")

        class _OneShot(QRunnable):
            def run(inner) -> None:  # pragma: no cover - a worker hop, exercised live
                image = fast_seek.decode_once(str(path), moment, box, video_size=video_size, cap=cap)
                if image is None:
                    # The still could not be read: the press has no picture, so the decoder must answer it after all
                    # (this is the only path where the routes skipped their own seek).
                    QTimer.singleShot(0, pane, lambda: self._decoder_answers_after_a_missed_still(source, moment))
                    return
                # The three-argument form: the pane is the CONTEXT, so the paint lands on the GUI thread.
                QTimer.singleShot(0, pane, lambda: self._paint_fast_frame(pane, moment, generation, image, source))

        QThreadPool.globalInstance().start(_OneShot())
        return True

    def _paint_fast_frame(self, pane, moment: float, generation: int, image, source: str) -> None:
        """Paint one one-shot seek picture - unless the epoch moved (another file, another press) while ffmpeg ran.

        A QUEUE picture goes through the queue pane's own `show_still`: its playhead, the bar's snapshot and the
        press's closure are the pane's bookkeeping, and a still that skipped them would paint while the bar stayed
        on the previous moment. A FILE picture uses the different publication point the finished file already has.
        """
        if int(getattr(self, "_result_generation", 0)) != int(generation):
            # The instrument for "the still never arrived": a dropped one-shot is otherwise indistinguishable from a
            # slow decoder, because the press still closes on the decoder's frame.
            telemetry.event("seek one-shot dropped", reason="epoch", route=source,
                            want=int(generation), have=int(getattr(self, "_result_generation", 0)))
            return
        if source == QUEUE_SOURCE:
            controller = getattr(self, "_queue", None)
            show_still = getattr(controller, "show_still", None)
            if callable(show_still):
                show_still(moment, image)
                telemetry.event("seek one-shot painted", route=source, seconds=f"{moment:.3f}")
                self._reposition_after_still(QUEUE_SOURCE, moment)
                return
        _pane_result(self, pane, moment, image, source=source)
        telemetry.event("seek one-shot painted", route=source, seconds=f"{moment:.3f}")
        fps = float(getattr(self, "fps", 0) or 0.0)
        self.observe_painted(moment, int(round(moment * fps)) if fps > 0 else None)
        self._reposition_after_still(source, moment)

    def _decoder_answers_after_a_missed_still(self, source: str, moment: float) -> None:
        """A one-shot that produced no picture hands the press back to the decoder - it is the only answer left."""
        telemetry.event("seek one-shot failed", route=source, seconds=f"{moment:.3f}")
        decoder = getattr(self, "_preview_decoder", None) if source == FILE \
            else getattr(self, "_queue_pane_decoder", None)
        if decoder is not None:
            try:
                decoder.seek(float(moment))
            except Exception as exc:
                log(f"preview: decoder could not take a missed still ({exc})")

    def _reposition_after_still(self, source: str, moment: float) -> None:
        """Move the pane's OWN decoder to the moment the still showed, once the picture is on screen.

        Both routes used to seek the decoder in the same breath as the still, and on the user's 2880x2160 output the
        two decoders then read the same 163 frames side by side: the press closed on whichever won (2535 ms), with the
        still arriving afterwards. The picture's answer is the still's; the decoder only has to stand where it stands
        before the next press or a Play, and that walk can happen behind the picture instead of in front of it.
        """
        decoder = getattr(self, "_preview_decoder", None) if source == FILE \
            else getattr(self, "_queue_pane_decoder", None)
        if decoder is None:
            return
        try:
            # EXACT: stand on the same frame the one-shot painted. The decoder's default playback floor picks the
            # frame BEFORE it, and the pane then adopts that neighbour one frame after the seek (2026-12-21:
            # `seek turnaround ... landed_time=139.512` followed by `source delivered pts=139.473`).
            decoder.seek(float(moment), exact=True)
        except TypeError:
            # A harness double with the old one-argument seek: the closest it can answer, and the test owns that.
            try:
                decoder.seek(float(moment))
            except Exception as exc:
                log(f"preview: reposition after the still failed ({exc})")
        except Exception as exc:
            log(f"preview: reposition after the still failed ({exc})")
        telemetry.event("seek decoder repositioned", route=source, seconds=f"{moment:.3f}")

    def _picture_seek_answer(self) -> int | None:
        """The seek generation the pane's current picture answers, or None when it is a streaming frame."""
        return _bridge_for(self).picture_seek_answer()

    def _picture_names_its_seek(self) -> bool:
        """Whether this producer can say WHICH request a picture answers at all.

        A stub reader and a backend older than the header field cannot, and there the media time is the only evidence
        there is. The real `DisplayReader` and `PreviewFeed` always can - and then `None` means "a streaming frame",
        which is the distinction that was missing. The rule lives with the bridge; these names stay for the harness
        tabs that bind them onto a duck-typed page.
        """
        return _bridge_for(self).picture_names_its_seek()

    def _picture_answers_seek(self) -> bool:
        """Whether the picture on hand is the answer to the seek the pane asked for.

        Identity, not proximity, and it fails CLOSED: a producer that names generations can only close a seek on the
        generation it asked for, so a named streaming frame is refused even though its media time is present. That is
        the defect this rule replaces - measured live (2026-11-24): a press at 1.888 s was closed by the streaming
        frame at 4.046 s (+2.158 s), because the streaming path names every frame it draws.
        """
        return _bridge_for(self).picture_answers_seek()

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

        from ...preview.facts import clip_duration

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
        edge - "увела туда же головку произведения несмотря на паузу" (measured 2026-11-24).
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
        # A HELD pane never stands at the produced edge. The fallback below is the render's share, and it exists for a
        # pane with no picture of its own - but while the transport is paused that number is the render HEAD, so the
        # readout claimed "we are at the newest rendered frame" over a picture that never moved (reported 2026-12-08:
        # "Paused, а оно играет и постоянно показывает будто бы мы прямо на последних отрендеренных кадрах";
        # measured in the preview log as `thumb == produced` with `fill = 0.0`). The held moment is the honest one.
        if bool(getattr(self, "_preview_paused", True)):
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
        announced, never compared, so it writes no line. The token itself is the job's (`generation`, phase 5b-4): the
        controller owns the field, this method adds the shadow's announcement on top of it.
        """
        serial = self._ensure_job().generation()
        if self._on_gui_thread():
            # The shadow lives on the GUI thread (plan P3b: it was created there for exactly this reason). The job
            # start mints from the render's WORKER thread - that number is announced by the hold that follows it on
            # the GUI thread (`_hold_pane_at_the_start`), so nothing is lost and no second thread touches the state.
            self._shadow_observe(SerialMinted(serial=int(serial)), MismatchView())
        return serial

    def _sync_compare_source(self) -> None:
        """The pane's own moment -> the register -> `pane.set_source`. Logic: `preview/compare.py::sync`."""
        self._ensure_compare().sync()

    def _source_tolerance(self) -> float:
        """Half the pane's own cadence: the largest distance that is still the same picture. Logic: `supply`."""
        return self._ensure_compare().tolerance()

    def _supply_compare_source(self) -> None:
        """Warm the decoder and ask for the lead only while nobody holds the moment. Logic: `supply`."""
        supply.supply_compare_source(self)

    def renderToPipeThread(
        self,
        renderQueue: RenderQueue,
    ):
        """The render pass's thread body. Logic: `preview/render_job.py::RenderJobController.worker`.

        The body - the queue loop, the `Popen`, the stream read to EOF, the failure sentences and the hand-over - moved
        to the job controller (phase 5b-4), with every call in the page's order. The name stays: the worker target
        reaches the controller, and this delegator is what a hand-wired tab's own call lands on.
        """
        self._ensure_job().worker(renderQueue)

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
        """The pass is over: the last numbers, the hand-over and the popups. Logic: `preview/render_job.py`.

        Wired to `UpdateGUIThread.finished` (see `startGUIUpdate`), so this lands on the GUI thread right after the
        worker stopped - the last tick a job gets. The whole body moved to the job controller (phase 5b-4): the frozen
        card, the hand-over to the finished file and the failure popup are the job's own sequence. A drag that spans
        the finish ends here too: the pane it was inspecting is about to be handed over.
        """
        self._end_pan()
        self._ensure_job().finish()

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

        Logic: `preview/render_job.py::RenderJobController.end_painters` (phase 5b-4). The order is the point of the
        moved body and is kept there: the tail goes first, the display block next, the one-frame loan last.
        """
        self._ensure_job().end_painters()

    def _request_start_hold(self, *, display_fed: bool) -> None:
        """Apply the job's start hold ON THE GUI THREAD (called from the render's worker).

        Logic: `preview/render_job.py::RenderJobController.request_start_hold` (phase 5b-4): the pane widget is the
        `QTimer.singleShot` context, so the retry lands on the widget's own thread - never written from the worker.
        """
        self._ensure_job().request_start_hold(display_fed=display_fed)

    def _hold_pane_at_the_start(self, *, display_fed: bool = False) -> None:
        """A render START leaves the pane a STILL picture at 0 s: no autoplay (measured 2026-12-02).

        Logic: `preview/render_job.py::RenderJobController.hold_at_start` (phase 5b-4), body and comments unchanged:
        the transport paused, the playhead at 0, this job's one-frame loan recorded before it is asked, a fresh shadow
        engine, and - for a display-fed export - the ask for frame 0.
        """
        self._ensure_job().hold_at_start(display_fed=display_fed)

    def _start_live_tail(self, path: str, *, reset_press: bool = True) -> None:
        """Ask for the live tail; the body and its state moved to `TailBridge.start` (phase 5b-3)."""
        self._tail_bridge.start(path, reset_press=reset_press)

    def _on_live_tail_edge(self) -> None:
        """The live tail froze on its last picture because the render has nothing more: show it as PAUSED.

        The tail stops itself at the produced edge (playback is only ever at the original speed, user 2026-12-08), but
        the transport is the page's state: without this the bar would keep a Play button promising motion the file
        cannot supply. `PreviewHost.set_paused` is the ONE transport entry - it writes the hold, applies it to whichever
        owner paints, and lets the bar observe the change, so this cannot disagree with a press.
        """
        if not getattr(self, "_live_tail", None):
            return
        self._ensure_host().set_paused(True)
        telemetry.event("preview", tail_stopped_at_edge=1)

    def _show_unprocessed(self, moment: float) -> None:
        """The asked moment is past what the render has produced: show the dark screen, not a decoded frame.

        The strip's grey band already says "not produced yet"; painting a picture there was a decode the render had not
        reached, and the unprocessed region shows the dark screen instead (2026-12-08). The pane keeps its matte, which
        IS the dark surface, so an empty picture is the honest one - and the playhead moves to the moment that was
        asked for, which is where the marker already stands.

        The moment is REMEMBERED as parked, because nothing else would ever come back for it: a held pane receives no
        streaming frames, so the dark plate outlived the production (measured 2026-12-10). `_reask_parked_moment` tries
        the file seam when the produced edge reaches it; no renderer decodes a frame on demand, so a pane whose output
        cannot be read while growing keeps this plate instead of asking for a model pass.

        The pane and the PRESENTER are emptied by one event: the sink drops its painter (`PreviewSink.clear`) and the
        engine is told (`Cleared`), because a sink that still names a painter over an empty pane is the disagreement
        every later frame and the poster fallback are then judged against. The fallback stays off while the moment is
        parked (`_update_run_card`), since the plate IS the picture the page chose for that time.
        """
        # A parked press has an ASKED fact of its own, stamped by the ask's one writer; the dark plate is also the
        # pane's accepted picture at that moment, so the legacy SHOWN field moves through its one setter too.
        seek.set_display_ask(self, pending=None, asked_moment=float(moment), why="parked")
        PreviewHostPort(self).set_shown_moment(float(moment), why="parked")
        self._pane_moment_known = True
        self._parked_moment = float(moment)
        self._parked_asks = 0
        self._parked_asked_at = 0.0
        sink = getattr(self, "_sink", None)
        if sink is not None:
            try:
                # The same explicit empty `_clear_pane` performs (`sink.clear`): the painter goes with the picture, so
                # no producer can present over the plate. The way back is the plate's own recovery - the bounded
                # re-ask of the parked moment - and not the poster fallback, which `_update_run_card` holds off
                # while a moment is parked.
                sink.clear()
            except Exception as error:
                log(f"preview: could not clear the presenter for {moment:.3f}s ({error})")
        pane = self.pane() if callable(getattr(self, "pane", None)) else None
        setter = getattr(pane, "set_frame", None)
        if callable(setter):
            try:
                setter(None)
            except Exception as error:
                log(f"preview: could not clear the pane for {moment:.3f}s ({error})")
        self._shadow_observe(Cleared(), self._shadow_owner_view())
        self._sync_preview_transport()

    #: How many times the tick may ask a parked pane for the moment it stands on. The placeholder is honest while the
    #: render has not produced the time; after production it is not, but neither is asking for ever.
    PARKED_ASKS = 3
    #: Seconds between those asks - longer than the pane's watch deadline (1.5 s), so every ask is judged before the next.
    PARKED_RETRY_S = 3.0

    def _forget_parked_moment(self, why: str) -> None:
        """Drop the parked moment: the picture is on screen, or nobody is waiting for that frame any more."""
        if getattr(self, "_parked_moment", None) is None:
            return
        moment = float(self._parked_moment)
        self._parked_moment = None
        self._parked_asks = 0
        self._parked_asked_at = 0.0
        log(f"preview: no longer waiting for {moment:.3f}s ({why})")

    def _pane_shown_time(self) -> float | None:
        """The media time of the picture on the pane, when the pane can name it (a harness double cannot)."""
        pane = getattr(getattr(self.page_handles, "proc", None), "previewLabel", None)
        named = getattr(pane, "shown_time", None)
        if not callable(named):
            return None
        try:
            return named()
        except Exception:
            return None

    def _produced_seconds_now(self, owner, duration: float) -> float:
        """What the render has produced, in seconds, read from the ONE band derivation the strip uses.

        A second `produced_seconds` call site here used to answer the parked-moment re-ask independently of the
        verdict's band; a re-ask now reads the same derivation (`_produced_for_band`) the state push feeds into
        `pane_verdict`, so the tick cannot disagree with the strip it is recovering.
        """
        total = float(getattr(self, "max_value", 0) or 0)
        produced = 0.0
        if total > 0:
            produced = max(0.0, min(1.0, float(getattr(self, "currentFrame", 0) or 0) / total))
        band = produced
        live_fraction = getattr(self, "_live_produced_fraction", None)
        if callable(live_fraction):
            try:
                band = float(live_fraction())
            except Exception:
                band = produced
        return self._produced_for_band(owner.kind, duration, fraction=band, rendering=True)

    def _reask_parked_moment(self) -> None:
        """A parked pane re-reads the moment once the render has PRODUCED it.

        The dark plate is honest while the time is unproduced; once it is produced the pane is the only thing still
        showing the placeholder, because a held pane is fed nothing (measured 2026-12-10: the render passed the moment,
        the frame existed in the file, and the pane kept the plate until the strip was pressed again). The 100 ms tick
        is the only clock a held pane has, so the recovery lives here: one seek of the live tail reading the growing
        output file when the produced edge reaches the parked moment, at most `PARKED_ASKS` of them, `PARKED_RETRY_S`
        apart. The removed on-demand display ask answered "nothing to ask" here and left the plate forever (live
        2026-12-14: `the render reached 24.400s; asking for that frame again ... nothing to ask` x3).
        """
        moment = getattr(self, "_parked_moment", None)
        if moment is None:
            return
        owner = _owner_of(self)
        if owner.kind not in (PreviewBackendKind.DISPLAY_FEED, PreviewBackendKind.LIVE_TAIL):
            return                         # only these two can answer a one-frame ask for the parked moment
        tolerance = 0.5 / max(1.0, float(getattr(self, "fps", 0) or 0.0) or 24.0)
        shown = self._pane_shown_time()
        if shown is not None and float(shown) >= float(moment) - tolerance:
            self._forget_parked_moment("the picture is on screen")
            return
        if not bool(getattr(self, "_preview_paused", False)):
            return                         # a playing pane is fed by the stream: the placeholder goes by itself
        ticket = getattr(self, "_press", None)
        if ticket is not None and getattr(ticket, "open", False):
            return                         # a press owns its own ask (and its own record, and its own deadline)
        duration = float(self._clip_duration(owner) or 0.0)
        if duration <= 0.0:
            return
        asks = int(getattr(self, "_parked_asks", 0) or 0)
        if asks >= self.PARKED_ASKS:
            return
        edge = self._produced_seconds_now(owner, duration)
        if edge + tolerance < float(moment):
            return                         # still not produced: the dark plate is the honest picture
        now = time.monotonic()
        if now - float(getattr(self, "_parked_asked_at", 0.0) or 0.0) < self.PARKED_RETRY_S:
            return
        sent = self._reread_parked_moment(moment)
        self._parked_asked_at = now
        self._parked_asks = asks + 1
        log(f"preview: the render reached {float(moment):.3f}s; reading that frame from the output file "
            f"(ask {self._parked_asks} of {self.PARKED_ASKS}, {'sent' if sent else 'nothing to read'})")

    def _reread_parked_moment(self, moment: float) -> bool:
        """Read the now-produced parked moment from the render's output file through the live tail.

        A seek past the produced edge shows the plate before the output-file route is known (the tail may not even
        exist yet); when the render reaches that moment, nothing decodes on demand any more (`request_display_seek`
        returns False by design), so the recovery must open/seek the tail - the same reader a press uses. The tail's
        published edge can be behind the renderer's band on a held pane, so the ask goes with `attempt_past_edge`.
        """
        live = getattr(self, "_live_tail", None)
        if live is None:
            options = getattr(self, "currentRenderOptions", None)
            path = str(getattr(options, "outputPath", "") or "")
            process = getattr(self, "renderProcess", None)
            if not path or process is None or process.poll() is not None:
                return False
            try:
                streamable = bool(seek._streamable_output(path))
            except Exception:
                streamable = False
            if not streamable:
                return False
            try:
                self._start_live_tail(path, reset_press=False)
                self._ensure_live_tail()
            except Exception as error:
                log(f"preview: could not start the tail for the parked moment ({error})")
                return False
            live = getattr(self, "_live_tail", None)
        if live is None:
            return False
        try:
            self._next_result_generation()
        except Exception as error:
            log(f"preview: could not mint the parked moment's generation ({error})")
            return False
        try:
            seek.ping_source_half(self, float(moment))
        except Exception:
            pass
        try:
            live.seek(float(moment), attempt_past_edge=True)
        except TypeError:
            # A harness double with the old one-argument seek: the closest it can answer.
            try:
                live.seek(float(moment))
            except Exception as error:
                log(f"preview: could not ask the tail for the parked moment ({error})")
                return False
        except Exception as error:
            log(f"preview: could not ask the tail for the parked moment ({error})")
            return False
        return True

    def _show_stopped_job_input(self) -> bool:
        """Put the stopped job's INPUT on the pane - the whole clip, in the original - and answer whether it is there.

        A STOPPED PASS HAS NO RESULT, but it still has a SUBJECT: the clip the person queued. The pane must show that
        clip whole and unprocessed - never the last rendered frame, never the PARTIAL output its attempt left (that
        fragment painted its produced prefix and the plate past the killed edge, measured 2026-12-11). The finished-file
        playback is the pane's own painter for "a file this app did not make"; a completed export hands its output
        through it, and a stopped job hands its input through the same route, held where the pane stands.
        """
        options = getattr(self, "currentRenderOptions", None)
        source = str(getattr(options, "inputFile", "") or "")
        try:
            readable = bool(source) and os.path.isfile(source)
        except OSError:
            readable = False
        if not readable:
            return False
        from ...preview.host import hold

        hold(self, True)
        self._start_preview_playback(source)
        log(f"preview: the pass stopped; the pane shows the job's INPUT {source!r} - the clip itself, unprocessed")
        return True

    def _clear_incomplete_job_pane(self) -> None:
        """A pass that stopped before its clip was complete shows its INPUT, whole and unprocessed.

        A STOP IS NOT A PAUSE (measured 2026-12-08: a forced stop left the last painted frame on the pane while the
        plate read "Video is not processed yet"). The 2026-12-08 rule emptied the pane; the user's rule is finer
        (2026-12-11): the picture must be the CLIP ITSELF, in the original - so the pane is not blank and the result is
        still absent. Two sources must never stand on it: the pass's partial output (a fragment presented as the clip),
        and the last rendered frame (a result that does not exist).

        Every painter of the finished job is stopped first, in the order the job's end installs them: the live tail (a
        queued frame from a stopped tail is refused anyway, see `TailBridge.on_frame`), the finished-file playback the
        hand-over may have opened over the partial file, and the queue decoder the queue tab's hand-over may have
        started on the item's input. Then the job's INPUT takes the pane, and only when there is no readable input does
        the pane fall back to the honest empty state.
        """
        self._stop_live_tail()
        self._stop_preview_playback()
        if self._queue_owns_pane():
            # The QUEUE tab owns the pane, so the picture on it must be the SELECTED ITEM's own file again - not the
            # stopped pass's partial output (this clear exists to prevent exactly that) and not an empty field either.
            # Clearing here took a selected queue item off the pane, stopped its decoder and zeroed the playhead, and
            # the Render Queue tab then showed nothing over a file that exists in full; choosing ANOTHER row worked,
            # because that path runs `show_item` again (measured 2026-12-10).
            queue = self._ensure_queue()
            queue.show_item(queue.selection() or "", float(getattr(self, "_queue_pane_position", 0.0) or 0.0))
            log("preview: the pass stopped; the queue tab owns the pane, so the item is shown again")
            self._sync_preview_transport()
            return
        self._stop_queue_decoder()
        if self._show_stopped_job_input():
            # The clip is the picture now: its own moment is a position in the SAME clip, so it is kept rather than
            # zeroed, and the transport is pushed for the file painter that just took the pane.
            self._pane_moment_known = True
            self._sync_preview_transport()
            return
        self._clear_pane()
        # No input to show: no result, no moment, a pane that holds nothing stands on nothing. The playhead is the one
        # field a clear deliberately leaves alone for the QUEUE hand-back (`_clear_pane`), so it is reset here through
        # its one setter, with the reason that names this lifecycle edge.
        PreviewHostPort(self).set_shown_moment(0.0, why="no-moment")
        self._pane_moment_known = False
        self._sync_preview_transport()
        log("preview: the pane is emptied - the pass stopped before its clip was complete and its input is unreadable")

    def _refresh_held_progress(self) -> None:
        """While the preview is paused, keep the strip's PRODUCED band honest without touching the playhead.

        The pane's `rendered` is a snapshot taken when a frame was painted, so a paused preview froze the band at
        whatever the renderer had produced at the moment of the pause - and a seek could not reach what had been
        produced since. The playhead must not move: only the two produced counters are refreshed.

        An EXPORT's pane has no tail (its painter is the display feed, see the user's `kind`), so "a tail is running"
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
            # nothing - measured in the user's own session (2026-11-24): `frames=0 paints=10 int_ms=100` while the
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
        """Build the tail on the GUI tick, once per job; body moved to `TailBridge.ensure` (phase 5b-3)."""
        self._tail_bridge.ensure()

    def stop_all_threads(self) -> None:
        """Join every QThread this tab owns - the window's one exit path calls it (`shutdown`).

        User saw `QThread: Destroyed while thread is still running` (2026-11-28). Each of these is joined on its own
        normal path, but a quit can land between a thread's start and its finish (the 100 ms clock, the live tail, the
        compare's source decoder), and a QThread whose Python object dies under a running thread prints exactly that.

        The finished-file playback (`_stop_preview_playback`, which also stops the compare source decoder) and the
        queue pane's decoder (`_stop_queue_decoder`) are stopped here too: the queue decoder got its own QThread on
        2026-12-19 and closing the window after looking at a queue item then aborted in Qt6Core at exit
        (`QThread: Destroyed while thread is still running` -> `0xc0000409`, WER 19:17). Every step is best-effort:
        an exit must never raise on its way out.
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
            self._stop_preview_playback()
        except Exception:
            pass
        try:
            self._stop_queue_decoder()
        except Exception:
            pass
        try:
            self._stop_live_tail()
        except Exception:
            pass
        try:
            self._stop_source_decoder()
        except Exception:
            pass

    def _stop_live_tail(self) -> None:
        """Release the tail; body and state moved to `TailBridge.stop` (phase 5b-3)."""
        if getattr(self, "_preview_stops_async", False):
            request = getattr(self._tail_bridge, "request_stop", None)
            if callable(request):
                request()
                return
        self._tail_bridge.stop()

    def _resume_tail_at_the_pane(self, tail) -> None:
        """On play, continue from where the PANE stands - the seeker position - not from the renderer's head.

        (measured 2026-11-25). The previous rule jumped to the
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
        # Frame 0 IS a position when the pane holds that picture. Read the PANE's own shown moment first (a poster
        # or first frame at 0.000 has shown_time() == 0.0 even though the poster commit does not write
        # `_pane_moment_known`), then the page flag, then the recorded playhead. Only a pane with NO moment at all
        # falls back to the render head: treating 0.0 as unknown sent Play on a pane showing frame 0 straight to the
        # render's tail (2026-12-19 sessions: pane 0.000, render head 9.591 -> first picture 9.635 / 7.256).
        shown = None
        reader = getattr(self, "_pane_shown_time", None)
        if callable(reader):
            try:
                shown = reader()
            except Exception:
                shown = None
        pane_known = shown is not None or bool(getattr(self, "_pane_moment_known", False))
        if shown is not None:
            pane = float(shown)
            if clip > 0.0:
                pane = min(max(0.0, pane), clip)
        target = pane if (pane_known or pane > 0.0) else head
        if target < 0.0:
            target = 0.0
        # `TailBridge.ensure` already asked for the same position a moment ago when the tail was built for this
        # Play (it starts at the pane / the render head). Asking again after the loop has opened would drop the
        # container and seek a second time - a whole second stall on a 4K growing file. One ask per target.
        last = getattr(tail, "requested_target", None)
        needs_seek = target > 0.0 or (last is not None and abs(float(last)) > 1e-6)
        if needs_seek and (last is None or abs(float(last) - float(target)) > 1e-6):
            tail.seek(target, attempt_past_edge=pane > 0.0)
        if target <= 0.0 and not pane_known:
            return
        log(f"preview transport: resuming at the pane's position {target:.3f}s "
            f"(pane {pane:.3f}s, render head {head:.3f}s = {produced:.1%} of {clip:.3f}s)")

    def _on_preview_pause_toggled(self, paused: bool) -> None:
        """The user held or released the picture: THE writer is `PreviewHost.set_paused` (phase 5b-6).

        Kept as a method because it is the page's named entry: the backends' `play`/`pause` call `_set_preview_paused`,
        and the harness drives this name unbound on a hand-built tab. It does nothing but delegate - the flag, the
        owner-specific effects and the shadow's `PauseToggled` all happen inside the presenter's state object.
        """
        self._ensure_host().set_paused(bool(paused))

    def _sync_preview_transport(self) -> bool:
        """Push the transport's state to the one bar. Logic: `transport.sync_preview_transport`."""
        deferred = bool(self.__dict__.get("_preview_state_push_deferred", False))
        return transport.sync_preview_transport(self, push=not deferred)

    # -- the control surface (plan-rve-preview-controls-frame-path-2026-11-25) -------------------------

    def _install_preview_controls(self) -> None:
        """Build the controller, the backend adapters and the two bars over the pane.

        The bar is the ONE transport (phase 5b-6): the page's hidden pause button was deleted, construction and handle
        included, so there is nothing to stand down here. The pane's painted strip is gone entirely (2026-11-27, plan
        P3) as well. The page keeps its own LMB compare/pan: the bars are children of the pane and only the controls
        take the mouse.
        """
        pane = getattr(getattr(self.page_handles, "proc", None), "previewLabel", None)
        if pane is None or not hasattr(pane, "set_view_mode"):
            return
        from ...preview.controller import PreviewController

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
            from ...preview.widgets.controls import PreviewControls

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
        # The pane is a QRhiWidget: a raster child updating over it makes Qt repaint every widget in the pane's
        # rect (measured 2026-12-21: 25 fps with the bars in the backing store, 60 fps with them composited in the
        # RHI pass). `enable_surface_compositing` is a no-op for a plain QWidget pane.
        enable_overlay = getattr(controls, "enable_surface_compositing", None)
        if callable(enable_overlay):
            enable_overlay()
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
        # could see - and at the payload's 1:1 that is a crop, not a zoom (measured 2026-11-26).
        pane = self.page_handles.proc.previewLabel
        ask = getattr(pane, "zoom_is_fit", None)
        fitted = False
        if callable(ask):
            try:
                fitted = bool(ask())
            except Exception:
                fitted = False
        self._preview_zoom_fit = fitted
        # The composed box follows the view (see `_pane_display_box`): on the FIT <-> ZOOM transition only, because every
        # wheel tick in between asks for the same box and a re-announce per event would reopen the item's decoder 20
        # times a second.
        applied = bool(getattr(self, "_pane_box_fit_applied", True))
        if bool(fitted) != applied:
            self._pane_box_fit_applied = bool(fitted)
            self._sync_pane_box_for_view()
        controller = getattr(self, "_preview_controller", None)
        if controller is not None:
            controller.observe(zoom=self._preview_zoom, zoom_fit=self._preview_zoom_fit)

    def _sync_pane_box_for_view(self) -> None:
        """A FIT <-> ZOOM transition changed the box the picture is composed in: tell the feed, re-open the item's decoder.

        A fitted view is composed at the pane's device box (sharp, and no full-resolution composition while watching);
        a zoom asks for the file's own pixels, so the writer must compose at that size and the item's decoder - whose
        `max_size` was fixed when it opened - must be reopened at the new cap. Measured 2026-12-10: without this the
        `draw` line kept `pic=1570x1178` at every zoom up to 7x, i.e. the quad magnified a fitted texture.
        """
        box = self._pane_display_box()
        own = self._pane_picture_size()
        job = getattr(self, "currentRenderOptions", None)
        try:
            log(f"preview: view box {box[0]}x{box[1]} (picture={own} "
                f"job={getattr(job, 'videoWidth', '?')}x{getattr(job, 'videoHeight', '?')}"
                f" applied={getattr(job, 'overrideUpscaleScale', None) or getattr(job, 'modelScale', '?')}"
                f" model={getattr(job, 'modelScale', '?')}"
                f" out={self._size_from_output_name(str(getattr(job, 'outputPath', '') or ''))})")
        except Exception:
            pass
        try:
            self._display_bridge.announce_box(box)
        except Exception as exc:
            log(f"preview: announcing the zoomed box failed ({exc})")
        if bool(getattr(self, "_preview_paused", False)):
            # A HELD pane is fed no streaming frames, so the box just announced would wait for a publication that never
            # comes: the full-resolution picture appeared only after the render was prodded back to life (measured
            # 2026-12-10). Ask for the moment the pane stands on - one frame, answered at the new box.
            self._reask_held_moment()
        if not self._queue_owns_pane():
            return
        if not self._queue_decoder_paints():
            # The pane is fed by the RENDER (the tab owns it, but the item shown IS the live job): announcing the box
            # above is the whole job - reopening the item's decoder would take the pane over and freeze it on the still
            # that decoder publishes (measured 2026-12-10: after 1:1 the pane stood at 4.505 s with the render at
            # 8.716 s and stopped drawing).
            return
        reopen = getattr(self._ensure_queue(), "reopen_at_current", None)
        if callable(reopen):
            try:
                reopen()
            except Exception as exc:
                log(f"preview: reopening the queue decoder at the zoomed box failed ({exc})")

    def _reask_held_moment(self) -> None:
        """Ask the renderer for the moment a HELD pane stands on, so a new box arrives as a picture, not later.

        Only for the display feed: a tail, a finished file or a queue item has its own decoder and its own re-open.
        The ask is the same one-frame loan a strip press writes (`preview.use_cases.seek.request_display_seek`), so it
        goes through the bridge and keeps `wanted` set until the answer lands.
        """
        try:
            from ...preview.inputs import inputs_of
            from ...preview.owner import owner_of
            from ...preview.state import PreviewBackendKind

            if owner_of(inputs_of(self)).kind is not PreviewBackendKind.DISPLAY_FEED:
                return
        except Exception:                      # pragma: no cover - a hand-built page keeps its old behaviour
            return
        clip = float(self._clip_duration() or 0.0)
        if clip <= 0.0:
            return                           # no timeline: a share cannot become seconds, nothing to ask for
        pane = getattr(getattr(self.page_handles, "proc", None), "previewLabel", None)
        named = getattr(pane, "shown_time", None)
        moment = None
        if callable(named):
            try:
                moment = named()
            except Exception:
                moment = None
        if moment is None:
            moment = float(getattr(self, "_preview_playhead", 0.0) or 0.0)
        fraction = max(0.0, min(1.0, float(moment) / clip))
        ask = getattr(self._display_bridge, "ask", None)
        if not callable(ask):
            return
        try:
            if ask(fraction, hold=True):
                log(f"preview: view box re-asked for the held moment {float(moment):.3f}s")
        except Exception as exc:
            log(f"preview: re-asking the held moment failed ({exc})")

    def _queue_decoder_paints(self) -> bool:
        """Whether the QUEUE ITEM'S OWN DECODER is the pane's painter right now (not the render's feed/tail).

        The user table answers it, the same answer every frame route asks - the tab's ownership flag alone is not
        enough: a tab that owns the pane while its item IS the live job is fed by the renderer, and the item's decoder
        existing does not make it the painter.
        """
        try:
            from ...preview.inputs import inputs_of
            from ...preview.owner import owner_of
            from ...preview.state import PreviewBackendKind

            return owner_of(inputs_of(self)).kind is PreviewBackendKind.QUEUE_FILE
        except Exception:  # pragma: no cover - a hand-built tab with no inputs keeps the old behaviour
            return bool(getattr(self, "_queue_pane_decoder", None) is not None)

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

        This is the ONE ceiling INPUT to the pane verdict, not a second authority beside it: the state push feeds
        it in as `askable_s` and reads the SAME number back from the verdict's inputs. It reads the band through
        `_produced_for_band` - one derivation, one place - so a harness double asking this helper directly answers
        the same number. The pane has no seek port (its painted strip and the fraction-valued `set_seek_ceiling`
        were deleted with it,
        audit 2026-11-27 §6.6), so nothing pushes a reach into a widget: the value is published through
        `PreviewState.seek_ceiling` on every state push and the transport clamps with it.
        """
        from ...preview.facts import reach_seconds

        produced = self._produced_for_band(owner.kind, duration, fraction=self._live_produced_fraction(),
                                           rendering=True)
        if owner.kind is PreviewBackendKind.QUEUE_FILE and self._queue_output_missing() and not self._engine_source_preview():
            # Nothing of this item exists to stand on: a press cannot start a timeline of produced frames (owner,
            # 2026-12-04). The bar still paints the item's length, white, with the "not processed yet" plate.
            return 0.0
        return reach_seconds(owner.kind, duration=duration, produced=produced,
                             any_frame=owner.may_seek_any)

    def _produced_for_band(self, kind, duration: float, *, fraction: float, rendering: bool) -> float:
        """What the strip's BLUE means: seconds the upscaler has produced (`preview.facts` is the one derivation).

        A finished file is fully produced. Everything else is a live render and the band is its progress - including an
        EXPORT whose pane follows the display feed: that pane used to report the whole clip as produced, so a render at
        14 % showed the whole bar blue and the grey "not upscaled yet" half never appeared (measured 2026-11-26). The feed can seek anywhere on demand, but that
        is the CEILING (`_preview_seek_ceiling`), not the produced share.
        """
        from ...preview.facts import produced_seconds

        if kind is PreviewBackendKind.QUEUE_FILE and self._queue_output_missing():
            # THE QUEUE ITEM HAS NO OUTPUT YET: the pane is showing the job's INPUT, and an input is not "produced" -
            # claiming the whole clip blue was the bar reading the source file as the result (measured 2026-12-04).
            # 0 seconds is the honest band: the timeline paints white, the plate states "not processed yet" at every
            # position, and the band starts growing from the renderer's own edge once the job writes.
            #
            # The band stays 0 while the pane PLAYS that input as a source preview too (measured 2026-12-10): the
            # file can be watched now, and nothing of it is upscaled, so blue would be a lie. What changes is the
            # plate and the reach, not the colour - see `_queue_source_preview`.
            return 0.0
        return produced_seconds(kind, fraction=fraction, duration=duration, rendering=rendering,
                                queue_rendering=self._queue_item_is_the_job())

    def _queue_output_missing(self) -> bool:
        """Whether the queue item on the pane has NO produced output file yet.

        `job_paths` (the queue controller's one resolver) answers the job's OUTPUT only when the job is `done` and
        that file exists; until then the pane shows the INPUT and `_queue_pane_output` is None. Reading the field -
        never re-deriving "done" - keeps the answer the same one the pane's file came from. An owner with no item
        path at all has not answered "which file", so it is not treated as a missing output (a harness double that
        names only the user must keep the old "a queue item is a finished file" answer).
        """
        if not self._queue_owns_pane():
            return False
        if not str(getattr(self, "_queue_pane_path", "") or ""):
            return False
        return not str(getattr(self, "_queue_pane_output", "") or "")

    def _queue_source_preview(self) -> bool:
        """Whether the pane is playing a queued item's own SOURCE because nothing is being rendered.

        The queue's row is a file; its OUTPUT is what an upscale would write. Until that file exists the pane can still
        show the file itself, and with no inference running there is nothing to wait for - so the whole clip is
        watchable: the transport plays it, a press reaches any moment, and no "not processed yet" plate stands over a
        picture that exists (measured 2026-12-10).

        The rule is the RENDER's state, not the row's: while a pass runs, the old reading holds for every queue item -
        a moment with no produced frame is "not processed yet", because the pane and the render's own counters must not
        disagree about the same clip. `idle` is the page's own answer (`_render_state`, the word the transport glyph
        follows), so a paused run is NOT idle: it is a job in flight and keeps the old rules.
        """
        if not self._queue_output_missing():
            return False
        if _pass_failed_here(self):
            # A CRASHED pass is not "nothing is being rendered, watch the file": the failure record is the page's own
            # (`render_job`'s `_render_failures`, cleared at every start), and the pane must say so instead of opening
            # the input over the moment the render died on (measured 2026-12-12 on the user's log: SIGTERM at 4.5 s
            # -> `source_preview` -> the plate hid and the queue decoder took seconds to bring a frame).
            return False
        state = str(getattr(self, "_render_state", "idle") or "idle")
        if state == "idle":
            return True
        # A STOPPED job's row is marked `cancelled` by the render worker BEFORE the GUI finish handler flips
        # `_render_state` to idle. In that gap the pane already shows the stopped job's INPUT (a cancelled pass has no
        # result), so the source-preview rule must hold too - otherwise the 100 ms tick painted the dark "not processed"
        # screen over that picture and hid it again a moment later (the dark flicker on Cancel).
        try:
            return self._queue_row_status() == "cancelled"
        except Exception:
            return False

    def _queue_pane_failed(self) -> bool:
        """Whether the queue item on the pane belongs to a job that FAILED.

        Read from the ROW's own status by INPUT path (the pane records the input it was opened from), so a requeue or a
        reorder cannot hand this item another row's status. The pane used to promise "Video is not processed yet" under
        a row that said "Failed" - two statements about one job, and only one of them true (user's report, 2026-12-09).
        """
        if not self._queue_owns_pane():
            return False
        wanted = str(getattr(self, "_queue_pane_input", "") or "")
        if not wanted:
            return False
        model = _queue_model(self)
        # Same index as `_row_status` (and for the same measured reason): one resolution per call, not one per
        # queued row. A model without the index keeps the scan below.
        finder = getattr(model, "row_for_input", None)
        if callable(finder):
            try:
                row = finder(wanted)
            except Exception:
                return False
            return row is not None and str(getattr(getattr(row, "state", None), "status", "") or "") == "failed"
        target = _resolved_path(wanted) or wanted
        try:
            rows = model.getQueue()
        except Exception:
            return False
        for row in rows:
            path = str(getattr(row, "inputFile", "") or "")
            if not path:
                continue
            same = (_resolved_path(path) == target) or path == wanted
            if same:
                return str(getattr(getattr(row, "state", None), "status", "") or "") == "failed"
        return False

    def _queue_row_status(self) -> str:
        """The status word of the queue row this pane belongs to (`-` when the pane is not a queue item)."""
        return _row_status(self)

    def _note_video_state(self) -> None:
        """Level 2: the VIDEO's state as it changes - running/paused/idle, the backend's phase word, the row's status.

        The engine trace says what the pane decided; it cannot say what the JOB is doing, and those are different
        questions ("cancelled", "paused", "the engine has not loaded yet"). One line per CHANGE of the triple, so the
        file reads as a timeline of the job instead of a flood of repeats (the 100 ms tick calls this).
        """
        if telemetry.level() < 2:
            return
        state = (str(getattr(self, "_render_state", "idle") or "idle"),
                 str(getattr(self, "status", "") or "-"),
                 _row_status(self))
        if state == getattr(self, "_video_state_last", None):
            return
        self._video_state_last = state
        telemetry.event("video", run=state[0], job=state[1], row=state[2])

    def _queue_item_is_the_job(self) -> bool:
        """Whether the item the Render Queue tab shows on the pane is the job being rendered.

        The queue item is a finished file, so its band is the whole clip - right for a file nobody is rendering, and a
        lie while that same item is the live job: the pane then shows the render's output, and the band must be the
        render's share (measured 2026-12-02). Compares the two paths, not the row index: a requeue/reorder must not turn
        the answer into "some other item".
        """
        shown = [str(getattr(self, "_queue_pane_path", None) or ""),
                 str(getattr(self, "_queue_pane_input", None) or "")]
        source = str(getattr(getattr(self, "currentRenderOptions", None), "inputFile", "") or "")
        if not source or not any(shown):
            return False
        # The pane shows the job's OUTPUT once it exists (`_show_queue_item` resolves input -> output), so the
        # identity is the job's INPUT, which the show path records beside it.
        wanted = _resolved_path(source)
        return any(_resolved_path(path) == wanted for path in shown if path) or source in shown

    def _push_preview_state(self) -> None:
        """Feed the controller the facts it cannot see: the pane's numbers, its owners, the probe's frame counts.

        ONE owner per snapshot: `PreviewHost.owner` is read once here, at the top, and every decision this push
        makes (the backend kind, the produced band, the reach) reads that one object. The frame branches that run on
        their own signals build their own read, at their own frame - a cached owner would go stale exactly where a
        one-frame loan lives.
        """
        self._preview_state_push_serial = int(self.__dict__.get("_preview_state_push_serial", 0)) + 1
        # The painter can change without a tab switch (the queue field fills while its tab is already current).
        self._shadow_owner_named()
        # ... and the display block can APPEAR after the job started (the engine build alone is tens of seconds): the
        # start's snapshot is not the fact, the block's own `attached` is (wave W4c2, B.8).
        self._shadow_display_attached()
        # ... and the HOLD can be written state-only (a job start/stop): the phase reads the engine's `paused`, so it
        # must be the page's hold before the phase is asked for (wave W4c1).
        self._shadow_hold_sync()
        controller = getattr(self, "_preview_controller", None)
        pane = getattr(getattr(self, "page_handles", None), "proc", None)
        pane = getattr(pane, "previewLabel", None)
        if pane is None:
            return
        owner = self._ensure_host().owner()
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
        from ...preview.backends import backend_for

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
        # it is what the BAR may claim: an empty pane has no mode, so no checked ring (measured 2026-11-26).
        has_picture = bool(has_frame or owners or rendering)
        source_preview = bool(self._engine_source_preview())
        # A pair is not "a source snapshot is decoded on the pane right now". A streaming render writes the SOURCE
        # time of every output frame into the .srcpts sidecar as it goes (backend/rve_backend/render_video.py:1608), so the
        # source half is obtainable for any written result while inference runs - the compare modes belong on screen
        # THEN, not only after a source frame happens to be painted. Only a pane whose result has not been written
        # (the unprocessed queue item) or one playing the item's own input has nothing to compare.
        has_pair = bool(has_picture and float(produced) > 0.0 and not source_preview)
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
        playable = bool(has_picture)
        cached = self.__dict__.get("_preview_backend_cache")
        if (cached is not None and cached[0] is controller and cached[1] is kind
                and cached[2] is tail and cached[3] is decoder and bool(cached[4]) == playable):
            backend = cached[5]
        else:
            backend = backend_for(self, kind, tail=tail, decoder=decoder, host_playable=playable)
            self._preview_backend_cache = (controller, kind, tail, decoder, playable, backend)
            controller.register_backend(kind, backend)
        controller.set_backend(kind)
        # The clip's NUMBERS are the phase's facts (wave W4c1): one event, one writer, and the ENGINE names the phase
        # from them. The page keeps the facts (it is the only reader of the renderer's counters); the decision moved.
        # The queue item's own-source fact (B.5) goes first: the reach computed just below reads the engine's copy of
        # it, and an announcement after the ceiling would leave the ceiling one push behind its own fact.
        self._shadow_source_preview(self._queue_source_preview())
        reach = self._preview_seek_ceiling(owner, duration)
        # A failed pass is a failure even where the row cannot say so: a preview has no row, and a killed export's row
        # carries the app's own classification. The plate's caption and its rule both read this flag.
        failed = bool(self._queue_pane_failed() or _pass_failed_here(self))
        # ONE verdict owns the plate, the band and the ceiling. The page supplies the facts it alone can read and
        # FORMATS the three values back out of the verdict's inputs - it never derives a second band, reach or plate.
        from ...preview.engine import pane_verdict, plate_stands

        verdict = pane_verdict(
            source_preview=bool(self._engine_source_preview()), failed=failed,
            has_picture=bool(has_frame), duration=duration, band_s=produced, askable_s=reach,
            moment_s=max(0.0, playhead), fps=fps, source=kind.value)
        produced = float(verdict.inputs.get("band_s", produced) or 0.0)
        reach = verdict.inputs.get("askable_s", reach)
        not_ready = plate_stands(verdict)
        self._shadow_progressed(produced=max(0.0, produced), duration=duration, reach=reach,
                                playhead=max(0.0, playhead), fps=fps, showable=has_picture, failed=failed)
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
            # The strip's band is the verdict's `band_s`, not the page's own second derivation.
            produced=max(0.0, produced),
            duration=duration,
            source_frames=source_frames,
            frames_done=frames_done,
            output_frames=output_frames,
            fps=fps,
            # The transport clamps with the verdict's `askable_s`, the same number the ceiling input carried.
            seek_ceiling=reach,
            mode=mode,
            has_pair=has_pair,
            zoom=zoom,
            zoom_fit=bool(getattr(self, "_preview_zoom_fit", True)),
            failed=failed,
            # The queue item is being played as its own SOURCE (nothing renders): the plate and the disabled transport
            # belong to the moments that do not exist while a run writes, not to a file nobody has touched. The
            # ENGINE's copy is read here (wave W4c2): the page announced the fact once, this push.
            source_preview=source_preview,
            # … and the phase is the ENGINE's answer to those facts, not a second derivation here (wave W4c1).
            phase=self._engine_phase(),
            # … and so is the PLATE (rule 10): FORMAT the same verdict the band and ceiling came from, so a failed
            # job is not read as "a source to watch" and the page cannot hold a second plate opinion.
            not_ready=not_ready,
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
        a refusal) and every derived number lived only in a widget. This line names the user, the clip's length, what
        is produced, where the picture is and whether a press ticket is open, so "the band says 20.6 s while the picture
        stands at 8.9 s" is a number in the log instead of an argument over a screenshot. Events are untouched: they are
        the user's evidence, and telemetry writes them at level 0.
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
            # The three verdict values the dump serves too: the same keys, so `state:preview` and the snapshot
            # line cannot describe a different pane from the one the control channel reads.
            "not_ready": None if state.not_ready is None else bool(state.not_ready),
            "band_s": float(state.produced),
            "askable_s": None if state.seek_ceiling is None else float(state.seek_ceiling),
            "ticket.open": bool(getattr(ticket, "open", False)) if ticket is not None else False,
            "epoch": None if epoch is None else int(epoch),
            # The VIDEO's own state, beside the pane's: a phase word from the engine's rule, the transport's run word
            # (idle/running/paused), the backend's phase as the run card shows it, and the queue row's status
            # (pending/running/finished/cancelled/failed). Without them the file could say "the pane is ready" about a
            # job that is cancelled, and "idle" about an engine that has not finished loading.
            "phase": state.phase.value,
            "run": str(getattr(self, "_render_state", "idle") or "idle"),
            "job": str(getattr(self, "status", "") or "-"),
            "row": self._queue_row_status(),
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
        pan_started = getattr(pane, "panStarted", None)
        if pan_started is not None:
            try:
                pan_started.connect(self._on_preview_pan_started)
            except Exception:
                pass
        self._preview_strip_wired_for = pane

    def _on_preview_pan_started(self) -> None:
        """A pan began: park playback so the frame under the pointer stops moving.

        Single mode's LMB drag and every mode's middle-button/compare drag call this. Without it the flash/source
        frame was asked at a moment the playing result had already left, so the comparison never matched until the
        hand let go (and the single-mode compare looked stuck 'thinking').
        """
        if not bool(getattr(self, "_preview_paused", True)):
            log("preview transport: pan started - pausing playback")
        # Always through the one pause path: the flag and the decoders can disagree (a tab hand-back can leave a
        # decoder playing under a held transport), and a pan on a moving picture is the reported bug either way.
        self._pause_pane_transport()

    def _start_preview_playback(self, path: str) -> None:
        """Play the finished file; body moved to `FileBridge.start` (phase 5b-3)."""
        self._file_bridge.start(path)

    def _stop_preview_playback(self) -> None:
        """Close the finished-file playback; body moved to `FileBridge.stop` (phase 5b-3)."""
        if getattr(self, "_preview_stops_async", False):
            request = getattr(self._file_bridge, "request_stop", None)
            if callable(request):
                request()
                return
        self._file_bridge.stop()

    # -- the queue pane: the Render Queue tab's pane is now owned by `self._queue` -------------------------
    #
    # The old names stay as thin delegators: tests, Qt wiring and the other page paths reach them by name. The logic,
    # the state and the comments moved to `src/preview/queue_pane.py`; the `host_*` methods below are the page-side
    # operations the controller calls (the six public ones first: pause/show_picture/open_playback/close_playback/
    # pane_box/source_name).

    def _queue_owns_pane(self) -> bool:
        """Whether the selected queue item, not the render, is the picture on the pane right now."""
        return self._ensure_queue().owns()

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
            # flash at 0.626 s once the render had finished, user 2026-12-02).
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
                if _same_file(shown, output) or shown == output:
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
            log("queue pane: the finished job is not re-shown - the queue tab does not own the pane")
            return
        options = getattr(self, "currentRenderOptions", None)
        if options is None or bool(getattr(options, "isPreview", False)):
            log("queue pane: the finished job is not re-shown - a preview is not a queue item")
            return
        source = str(getattr(options, "inputFile", "") or "")
        output = str(getattr(options, "outputPath", "") or "")
        if not source or not output:
            log(f"queue pane: the finished job is not re-shown - no input/output path ({source!r}, {output!r})")
            return
        try:
            if not os.path.isfile(output):
                # THE OUTPUT ARRIVES LATE: the muxer gives the file its final name after the process exits, and this
                # runs BEFORE the hand-over (`finish` calls it first so the generation moves while the feed still owns
                # the picture). A silent return here left the pane on the job's INPUT for ever - the compare then
                # refused a FINISHED item with "has no produced output yet" (user's log, 2026-12-04, and the same
                # sentence is the last line of it). `finish` calls this again after the hand-over.
                log(f"queue pane: the finished job is not re-shown yet - {output!r} is not readable at this moment")
                return
        except OSError:
            return
        # The moment on the pane: the picture the person watched (a scrub included) is the moment the produced file
        # belongs at. `preview.use_cases.job` decides the same position a few lines later for the finished-file
        # decoder; here it is handed to the queue pane's own decoder, which is what paints this tab.
        moment = float(getattr(self, "_preview_playhead", 0.0) or 0.0)
        self._show_queue_item(source, position=moment if moment > 0.0 else None)

    def _queue_pane_shows_result(self) -> bool:
        """Whether the pane's picture is a RESULT with a compare - the SINK is the source of truth.

        A harness double with the page's fields but no controller gets the original field-only answer here; a tab
        with `self._queue` gets the controller's decision (the same rule, moved).
        """
        queue = getattr(self, "_queue", None)
        if queue is not None and callable(getattr(queue, "shows_result", None)):
            return queue.shows_result()
        sink = getattr(self, "_sink", None)
        if sink is not None:
            source = sink.current_source()
            if source == QUEUE_SOURCE:
                shown = str(getattr(self, "_queue_pane_path", None) or "")
                produced = str(getattr(self, "_queue_pane_output", None) or "")
                # ONE path identity: `owner_of` compares `realpath`s, and a raw string compare here answered
                # "not the result" for the same file reached through another spelling (2026-12-03 review).
                return _same_file(shown, produced)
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

        While a queue press is unanswered the marker stands on the REQUESTED time, the same rule `_result_playhead`
        follows for the render's own routes. Reading only the painted picture here let the 100 ms tick overwrite the
        controller's target with the old frame and bounce the bar's thumb backwards between key presses.
        """
        ticket = getattr(self, "_press", None)
        if (ticket is not None and ticket.open and ticket.target_s is not None
                and str(getattr(ticket, "route", "") or "") == "queue"):
            return float(ticket.target_s)
        return self._ensure_queue().playhead()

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
        """The item the queue tab may show: the remembered path, while the queue still HOLDS that file."""
        return self._ensure_queue().selection()

    def _on_queue_row_changed(self, row: int) -> None:
        """A queue row was selected (a click, or the list's own selection move): that file goes on the pane."""
        self._ensure_queue().on_row_changed(row)
        # The ribbon states the SELECTED item's plan; a selection move must repaint it, not wait for a widget change.
        self._schedule_pipeline_refresh()
        # The field may have filled while the queue tab was already current: the engine hears the new painter here.
        self._shadow_owner_named()

    def _follow_queue_source(self) -> None:
        """Point the compare's own decoder at THIS picture's source; reopen when another file was open."""
        self._ensure_queue()._follow_queue_source()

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


    def _show_queue_item(self, path: str, position: float | None = None) -> None:
        """One decoder on the selected file, held at its remembered playhead (`self._queue_pane_positions`).

        `position` is the moment a caller already knows (the finish hand-over): the produced file is a new path with
        no memory of its own, and opening it at 0 threw away the frame the person was looking at.
        """
        self._ensure_queue().show_item(path, position=position)
        self._shadow_owner_named()

    def _new_queue_decoder(self):
        """Build the queue decoder at the pane's box; `None` when this build has no `max_size` (an older decoder)."""
        return self._ensure_queue().new_decoder()


    def _on_queue_pane_frame(self, frame) -> None:
        """One frame from the queue decoder: painted only while the queue tab still owns the pane."""
        self._ensure_queue().on_frame(frame)

    def _remember_queue_position(self) -> None:
        self._ensure_queue()._remember_queue_position()

    def _stop_queue_decoder(self) -> None:
        """Release the queue decoder: nothing decodes while the queue tab does not own the pane."""
        self._ensure_queue()._stop_queue_decoder()

    def _repaint_render_owner(self) -> None:
        """Hand the pane back to whoever followed the render, standing where IT stood."""
        self._ensure_queue().repaint_render_owner()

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
        handed back to it, and zeroing it here would lose the position the user asked to keep. A gesture cannot
        outlive the picture it was inspecting, so the pane's own ender is asked first.
        """
        self._end_pan()
        self._forget_parked_moment("the pane was cleared")
        pane = getattr(getattr(self.page_handles, "proc", None), "previewLabel", None)
        if pane is None:
            # The USER's answer, not the sink's: `clear()` empties the sink's painter (`_current_source = None`) by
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
        self._ensure_queue().reset_position()
        try:
            if hasattr(pane, "set_progress"):
                pane.set_progress(rendered=0, total=0, playhead=0.0, duration=0.0)
        except Exception:
            pass
        self._shadow_observe(Cleared(), self._shadow_owner_view())

    # -- host surface for QueuePaneController --------------------------------------------------------

    def pause(self) -> None:
        """The one pause the queue hand-back asks for (the controller calls this exactly once per release)."""
        self._pause_pane_transport()

    def show_picture(self, source, moment, image, *, index=None, gui_ms=None, epoch=None) -> None:
        """Hand one RESULT picture to the pane - the same publication point every other frame route uses.

        `epoch` is the producing instance's stamp (wave W2): the queue controller passes its decoder's own number so a
        superseded decoder's queued picture is refused instead of being re-stamped by this funnel.

        The picture's DECLARED origin and instance (stamped by the producer) are forwarded here, and only here: the
        funnel is a carrier, never a second authority (measured 2026-12-13 on the user's log: a queue frame reached
        the sink with `instance=None` and an origin the sink had to DEFAULT from the source name, because this call
        dropped both stamps and the producer's `image.origin` write had no reader).
        """
        pane = getattr(getattr(self.page_handles, "proc", None), "previewLabel", None)
        if pane is None:
            return
        plane_set = getattr(image, "planes", None)
        if plane_set is not None and str(getattr(image, "format", "") or "") in ("yuv420p", "yuv420p10le"):
            _pane_result_planes(self, pane, plane_set, tuple(getattr(image, "strides", ()) or ()),
                                int(image.width), int(image.height), source=source, index=index,
                                pts=moment, format=str(image.format),
                                color_space=getattr(image, "color_space", None),
                                color_range=getattr(image, "color_range", None),
                                gui_ms=gui_ms, epoch=epoch, origin=getattr(image, "origin", None),
                                instance_id=getattr(image, "instance_id", None))
            return
        if hasattr(pane, "set_frame") or hasattr(pane, "set_result"):
            _pane_result(self, pane, moment, image, source=source, index=index, gui_ms=gui_ms, epoch=epoch,
                         origin=getattr(image, "origin", None),
                         instance_id=getattr(image, "instance_id", None))
        elif hasattr(pane, "setPixmap"):
            pane.setPixmap(self.getRoundedPixmap(QtGui.QPixmap.fromImage(image), corner_radius=10))

    def pane_prefers_planes(self) -> bool:
        """Whether the pane accepts planar `PreviewFrame`s (the GPU surface); the raster `ImageLabel` does not."""
        pane = getattr(getattr(getattr(self, "page_handles", None), "proc", None), "previewLabel", None)
        return callable(getattr(pane, "set_frame", None))

    def show_picture_planes(self, source, moment, planes, strides, width, height, *, index=None,
                            gui_ms=None, epoch=None, origin=None, instance_id=None,
                            format: str = "yuv420p10le", color_space=None, color_range=None) -> None:
        """Hand one planar picture to the pane through the existing planes result funnel (no QImage on the GUI).

        The queue decoder's GPU path publishes native YUV planes here, with the same sink decision, epoch/origin/
        instance passport and `set_frame_planes` commit `_pane_result_planes` already owns.
        """
        pane = getattr(getattr(getattr(self, "page_handles", None), "proc", None), "previewLabel", None)
        if pane is None:
            return
        if hasattr(pane, "set_frame_planes") or hasattr(pane, "set_frame") or hasattr(pane, "set_result"):
            _pane_result_planes(self, pane, planes, strides, int(width), int(height),
                                source=source, index=index, pts=moment, format=str(format),
                                color_space=color_space, color_range=color_range,
                                gui_ms=gui_ms, epoch=epoch, origin=origin, instance_id=instance_id)

    def open_playback(self, path, position) -> None:
        """Re-open the render's finished file on the hand-back; the page's `_preview_playhead` is the render's head."""
        self._start_preview_playback(path)

    def close_playback(self) -> None:
        """Stop the finished-file publisher so an empty queue field has no late frames."""
        if getattr(self, "_preview_decoder", None) is not None or bool(getattr(self, "_playback_tail", False)):
            self._stop_preview_playback()

    def pane_box(self) -> tuple[int, int]:
        """The pane's device box - the decode cap for the queue item (never the file's full resolution)."""
        return self._pane_display_box()

    def source_name(self) -> str:
        """The compare source this pane names (the selected job's input while the queue owns the pane)."""
        return self._compare_source_path()

    def queue_jobs(self) -> list:
        return self._queue_jobs()

    def selection(self) -> str | None:
        return self._queue_selection()

    def show_item(self, path: str) -> None:
        self._show_queue_item(path)

    def new_decoder(self):
        return self._new_queue_decoder()

    def repaint_owner(self) -> None:
        self._repaint_render_owner()

    def follow_source(self) -> None:
        self._follow_queue_source()

    def reset_press(self) -> None:
        self._reset_press_for_job()

    def wire_strip(self) -> None:
        self._wire_preview_strip()

    def sync_transport(self) -> None:
        self._sync_preview_transport()

    def observe_owner(self, event, view: MismatchView | None = None) -> None:
        self._shadow_observe(event, view if view is not None else self._shadow_owner_view())

    def name_owner(self) -> None:
        """Name the user table's painter NOW - the hand-back's frames must meet an engine that already knows."""
        self._shadow_owner_named()

    def observe_source_opened(self) -> None:
        self._shadow_observe(SourceOpened(Source.QUEUE), MismatchView())

    def observe_painted(self, pts, index) -> None:
        session_of = getattr(self, "_press_session", None)
        if callable(session_of):
            from ...preview.session import Painted

            try:
                session_of().observe(Painted(media_time=pts, index=index))
            except Exception:
                pass

    def clear_pane(self) -> None:
        self._clear_pane()

    def update_wanted(self) -> None:
        self._update_display_wanted()

    def mint_generation(self) -> int:
        return self._next_result_generation()

    def push_state(self) -> None:
        self._push_preview_state()

    def forget_source_crop(self) -> None:
        self._source_crop_unknown_logged = False

    def stop_source_decoder(self) -> None:
        self._stop_source_decoder()

    def open_source_decoder(self) -> bool:
        return self._open_source_decoder()

    def compare_mode_active(self) -> bool:
        return self._compare_mode_active()

    def stop_playback_tail(self) -> None:
        self._stop_live_tail()

    def render_head(self, tail) -> float:
        return self._render_head_seconds(tail)

    def clip_duration(self) -> float:
        return self._clip_duration()

    def produced_fraction(self) -> float:
        return self._live_produced_fraction()

    def request_seek(self, fraction) -> bool:
        return self._request_display_seek(fraction, hold=True)

    def hold_render(self) -> None:
        """Hold the picture without running the transport's effects (the queue's tab switch owns its own pause).

        Logic: `PreviewHost.set_held` - the state-only write; the flag has exactly one owner since phase 5b-6.
        """
        self._ensure_host().set_held(True)

    def item_is_the_job(self) -> bool:
        return self._queue_item_is_the_job()

    def shown_time(self):
        proc = getattr(getattr(self, "page_handles", None), "proc", None)
        reader = getattr(getattr(proc, "previewLabel", None), "shown_time", None)
        if callable(reader):
            try:
                return reader()
            except Exception:
                return None
        return None

    def sink_accepts(self, source) -> bool:
        sink = getattr(self, "_sink", None)
        if sink is None:
            return True
        try:
            return bool(sink.accepts(source))
        except Exception:
            return False

    def facts(self):
        """One live read of the page state the controller's decisions need (no writes, no widget calls)."""
        sink = getattr(self, "_sink", None)
        source = None
        if sink is not None and callable(getattr(sink, "current_source", None)):
            try:
                source = sink.current_source()
            except Exception:
                source = None
        process = getattr(self, "renderProcess", None)
        options = getattr(self, "currentRenderOptions", None)
        display = getattr(self, "_display", None)
        queue = getattr(getattr(self, "parent", None), "renderQueue", None)
        return SimpleNamespace(
            has_queue=callable(getattr(queue, "getQueue", None)),
            has_sink=sink is not None,
            sink_source=source,
            live_tail=getattr(self, "_live_tail", None),
            preview_decoder=getattr(self, "_preview_decoder", None),
            preview_playhead=getattr(self, "_preview_playhead", 0.0),
            pane_moment_known=bool(getattr(self, "_pane_moment_known", False)),
            playback_path=getattr(self, "_preview_playback_path", None),
            playback_tail=bool(getattr(self, "_playback_tail", False)),
            source_decoder=getattr(self, "_source_decoder", None),
            source_decoder_path=getattr(self, "_source_decoder_path", None),
            rendering=process is not None and process.poll() is None,
            form_input=str(getattr(options, "inputFile", "") or ""),
            form_output=str(getattr(options, "outputPath", "") or ""),
            display_attached=display is not None and bool(getattr(display, "attached", False)),
        )

    def _preview_session(self):
        """The pane's press session: the controller's one, or a page-local one for a tab wired by hand.

        The page does not create press records itself any more (plan P1): the session owns the ticket and the epoch.
        A tab built without a controller (the harness's `object.__new__` style, the pane's own legacy strip signal)
        still gets a session, so the routing below has one code path. Every access re-points the session's `dump()`
        at THIS page's read (plan P5), so the debug channel never describes a pane with another page's facts.
        """
        session = self._preview_session_existing()
        if session is None:
            from ...preview.session import PreviewSession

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

        Reads the one user decision, the controller's state and the scrubber's own last paint, and writes nothing: no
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
            # The plate's answer (rule 10) as the ENGINE named it - the same boolean the dark screen and the caption
            # act on, so a probe can read "the pane says not ready" without parsing `log.txt`.
            "not_ready": None if state is None else state.not_ready,
            # The verdict's band and askable ceiling, read from the SAME state the bars paint (not re-derived here).
            "band_s": None if state is None else float(getattr(state, "produced", 0.0) or 0.0),
            "askable_s": None if state is None or state.seek_ceiling is None else float(state.seek_ceiling),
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
        """The pane's session with this page's landing-line formatter attached. Logic: `preview/compare.py`."""
        return self._ensure_compare().press_session()

    def _on_preview_settled(self, settle) -> None:
        """Format the user's landing line for a ticket the SESSION closed. Logic: `preview/compare.py::on_settled`."""
        self._ensure_compare().on_settled(settle)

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
        """Close the pane's open ticket because the JOB changed: a press cannot outlive it. Logic: `preview/compare.py`."""
        self._ensure_compare().reset_press()

    def _on_preview_seek(self, fraction: float) -> bool:
        """Route a press or a drag on the strip; a REFUSED press changes nothing (no token, no register). Logic: `seek`.

        Returns the ROUTE's answer (audit §6.4): True when a route took the press, False on every refusal path. The
        page is the host the adapter calls, so this value is what `PreviewSession.seek_to` and the controller read - a
        refused press must not look accepted. The shadow sees the same answer after the route ran; it never mints.
        """
        before = int(getattr(self, "_result_generation", 0))
        # A NEW press supersedes the moment an earlier one parked on: that plate will never be asked for again.
        self._forget_parked_moment("a new press")
        served = bool(seek.on_preview_seek(self, fraction))
        after = int(getattr(self, "_result_generation", before))
        # The press is made under the epoch it was made in; the page's mint inside the route has already been
        # announced to the engine (`SerialMinted`, from `_next_result_generation`), so the engine's own press-mint
        # cannot run ahead of the page's. `_seek_generation` is read AFTER the route, like the mint, for a picture
        # already in flight from the retired ask seam; a seek itself writes no generation.
        self._shadow_observe(Press(serial=before, served=served,
                                   seek=getattr(self, "_seek_generation", None)),
                             self._shadow_view(minted=after != before))
        return served

    def _request_display_seek(self, fraction: float, *, hold: bool) -> bool:
        """The legacy one-frame ask seam; always False now. Logic: `seek`.

        No renderer renders a frame on demand: a seek reads the frame it WROTE from the output file through the live
        tail, and an output that cannot be read while growing keeps the last rendered frame. The page keeps the name
        because the start hold and the parked-moment tick still call it, and because hand-built pages provide it; the
        use case writes no ask, loan, generation or `wanted` byte and reports the reason once.
        """
        return self._display_bridge.ask(fraction, hold=hold)

    def _renew_start_loan(self) -> None:
        """Ask again for the one frame a HELD pane stands on, while no picture answers the ask.

        The whole rule, its measured history and its bounded retry live with the bridge now
        (`preview/display_bridge.py::_renew_start_loan`); this name stays for the tick, the harness and the shadow.
        """
        return self._display_bridge._renew_start_loan()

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
        """Open the compare's source decoder. Logic: `preview/compare.py::open_source_decoder` (phase 5b-5)."""
        return self._ensure_compare().open_source_decoder()

    def _warm_source_decoder(self) -> None:
        """Open the compare decoder before the mode needs it. Logic: `preview/compare.py::warm_source_decoder`."""
        self._ensure_compare().warm_source_decoder()

    def _on_original_requested(self, seconds: float, *, span: bool = False) -> None:
        """Decode ONE source frame at the playhead for the LMB compare. Logic: `preview/compare.py::ask`.

        This name is the signal's connection target (`_wire_preview_strip`) and what the harness calls on tabs it
        builds by hand, so it stays the page's entry point - one line, and the ask's body (its record, the decoder
        request and the point/span distinction) lives in the controller.

        A compare mode's OPEN is told apart from a transport move here, because the signal carries only seconds: the
        pane keeps the reason beside it (`original_ask_reason()`), and a mode entry is the gesture for a pair - it asks
        for the shown moment now instead of inheriting the standing fill's bounded retry (`compare.ask(mode_entry=…)`).
        """
        mode_entry = False
        pane = getattr(getattr(self.page_handles, "proc", None), "previewLabel", None)
        reason_of = getattr(pane, "original_ask_reason", None)
        if callable(reason_of):
            try:
                mode_entry = str(reason_of()) == "mode"
            except Exception:
                mode_entry = False
        # Single mode's LMB press is the compare flash: park a playing pane BEFORE the source ask, so the moment
        # asked for is the moment that stays on screen and the pair can match (a moving playhead made the flash
        # chase a result frame that had already advanced). Compare modes keep playing unless a pan starts.
        try:
            mode_now = pane.view_mode() if callable(getattr(pane, "view_mode", None)) else "single"
        except Exception:
            mode_now = "single"
        if mode_now == "single" and not bool(getattr(self, "_preview_paused", True)):
            log("preview transport: compare press in single mode - pausing playback")
            self._pause_pane_transport()
        self._ensure_compare().ask(seconds, span=span, mode_entry=mode_entry)

    # -- the compare's source half: decoded AHEAD of the playhead, shown in step --------------------

    def _compare_fps(self) -> float:
        """The source's frame rate, with a usable fallback. Logic: `preview/compare.py::fps`."""
        return self._ensure_compare().fps()

    def _compare_lead(self) -> float:
        """How far ahead of the playhead the source half is kept, in seconds. Logic: `preview/compare.py::lead`."""
        return self._ensure_compare().lead()

    def _compare_playhead(self) -> float:
        """The time of the RESULT picture on screen - ONE clock for the pair.

        `_result_playhead` is the transport's notion (it follows a press's target before the answer lands), while the
        pane names the picture it actually painted. Two clocks meant two different "now"s: the source was selected
        against one and the result painted at the other, so the pair flipped between a frame and its neighbour - measured
        2026-11-26, 135 source pictures in 4 s against ~96 result frames, a third of them one frame behind. The pane's own
        time wins when it has one; the transport's is the fallback for a pane that names nothing.

        The press half below is the compare's own record now (`CompareController.ticket`), so the ticket that names this
        moment is the one the ask and the routes share - never a page copy of it.
        """
        # A PRESS names the moment before its picture lands: the pane still holds the previous frame, and the pair
        # would be asked for that frame instead of the one the person scrubbed to (measured 2026-12-03). While the ticket is open its target is the
        # result's stand, exactly as the marker's own fallback (`_result_playhead`) already reads it; once the answer
        # paints, the pane's own time takes over again.
        spot = self._ensure_compare().ticket()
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
        """One entry point for "the result was just painted; give it its other half". Logic: `compare.paint_for`."""
        self._ensure_compare().paint_for(playhead)

    def _source_fill(self, playhead: float) -> None:
        """One ask in flight, the lead, the pause policy, the arrival counter. Logic: `compare.source_fill`."""
        self._ensure_compare().source_fill(playhead)

    def _on_original_frame(self, frame) -> None:
        """The decoder's source frame: OFFER it to the register, never write the pane. Logic: `compare.on_frame`."""
        self._ensure_compare().on_frame(frame)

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
        """Close the decoder, its thread and the register it filled. Logic: `compare.stop_source_decoder`."""
        self._ensure_compare().stop_source_decoder()

    def request_stop_source_decoder(self) -> None:
        """Retire the compare source decoder off the GUI thread (the render start's non-blocking stop)."""
        self._ensure_compare().request_stop_source_decoder()


    def _pane_frame_report(self, stats) -> None:
        """One line per second: what the tail/decoder handed the pane and where it stopped.

        A frame that arrives and paints nothing has three possible reasons (the feed owns the pane, the user kind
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

    def _on_preview_frame(self, frame, source: str | None = None, epoch=None) -> None:
        """One decoded frame from a preview's live tail (or a finished file): RGB24 bytes -> QImage -> the pane.

        An EXPORT's pane has two possible painters if the output is followable: the display feed and the tail. One
        picture, one painter - the display feed wins and the tail's frame is dropped here. That is the rule the deleted
        640x360 channel broke: two writers raced for the same surface, so the pane flickered between a thumbnail and a
        decoded frame and neither could be trusted. A preview keeps its tail as the only painter (`wanted` stays 0) -
        except while the pane waits for the one frame a strip press asked the block for: the user admits the feed for
        exactly that frame (`may_paint`), so a tail frame arriving in the meantime is dropped here, not painted over it.

        `frame_ready` is delivered queued, so a tail stopped at the job's end can still deliver a frame it emitted
        before the stop. Such a frame has no current user (the user's `kind` is `NONE`: the tail is gone, and
        playback of a finished file installs its own decoder) and is dropped: a zombie painter is the same rule
        violation as an early one.
        """
        owner = _owner_of(self)
        # The producer NAMES itself (2026-12-03 review): deriving the name from `_live_tail` at DELIVERY made a queued
        # tail frame look like a finished file once the tail stopped, so the hand-over could admit the previous
        # painter's picture. The signal connection supplies the name; the fallback is only for harness doubles.
        source = source or (TAIL if getattr(self, "_live_tail", None) is not None else FILE)
        stats = getattr(self, "_pane_frame_stats", None)
        if stats is None:
            stats = self._pane_frame_stats = {"got": 0, "may": 0, "kind": 0, "painted": 0, "at": time.monotonic()}
        stats["got"] += 1
        sink = getattr(self, "_sink", None)
        if sink is not None:
            # ONE gate: the sink's name-only adapter asks the same `decision.may_paint`. A frame it does not admit is
            # dropped here, before its side effects (the playhead, the pair) could run for a picture nobody shows.
            if not sink.accepts(source):
                stats["kind"] += 1
                self._pane_frame_report(stats)
                return
        else:
            if owner.may_paint:
                stats["may"] += 1
                self._pane_frame_report(stats)
                return
            if owner.kind in (PreviewBackendKind.NONE, PreviewBackendKind.QUEUE_FILE):
                stats["kind"] += 1
                self._pane_frame_report(stats)
                # `QUEUE_FILE`: the queue item's own decoder is the pane's one painter while its tab is current; a render
                # frame arriving here is the second painter the user's kind exists to rule out.
                return
        # The page is the one entry: it decides the producer's NAME and the gate; the arrival (the moment, the
        # planes/QImage commit, the playhead and the pair) belongs to the named file follower (phase 5b-3).
        if source == TAIL:
            _follower_for(self, "tail").on_frame(frame, epoch=epoch)
        else:
            _follower_for(self, "file").on_frame(frame, epoch=epoch)

    def onRenderCompletion(self):
        # `eta`/`fps` are NOT zeroed here any more (measured 2026-12-02). This runs before `guiChangesOnRenderCompletion` - the thread it stops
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


    def _engine_history(self) -> BuildHistory:
        """The recorded build durations, loaded once per process from the service state dir."""
        history = self._build_history
        if history is None:
            settings = getattr(self, "settings", None)
            history = self._build_history = load_engine_build_history(
                getattr(settings, "settingsFile", None))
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

    #: How many of the once-a-second status rows the log KEEPS: a row per second is written and kept, the way ffmpeg's
    #: own progress lines read, so the run's history of rate / ETA / frame is still there afterwards (measured
    #: 2026-12-08). A window, not the whole run: a 10-hour render (36 000 seconds) must not grow the pane's model
    #: without limit, and the ask was ffmpeg's behaviour - a line a second, readable afterwards. Ten minutes of seconds is
    #: the practical history of a render segment, and the console's price for it is a full `set_lines` rebuild once a
    #: second past the window (~2.5 ms for 3000 rows, measured; the freeze of 2026-11-22 was that rebuild TEN times a
    #: second, not once). Past ten minutes the oldest rows leave; nothing above them is ever touched.
    LOG_STATUS_ROWS_KEPT = 600

    #: How many log lines the pane's model keeps in total (status rows are a slice of these). A log is read, not owned:
    #: 10 000 lines is hours of a render, and the console's own cap is the same number so the two cannot disagree
    #: (`pages/logs_page.py` passes it to `ConsoleView.set_max_lines`). Measured 2026-12-08: without a cap the model grew
    #: for the length of the run, and every `set_lines`/prefix check paid for rows nobody could scroll back to.
    LOG_LINES_KEPT = 10_000

    def _append_status_line(self) -> None:
        """The curated once-a-second line: `frame 345/9650 · reused 200 (58%) · 0.53 fps · ETA 0:12:10`.

        Every number is one this tick already carries (`_sync_render_status` wrote them - including the reuse gate's
        two counters, which arrive through the status record); the backend's own `FPS: ... ETA:` and periodic
        `reuse:` lines stay filtered, so the pane never states the same pair twice.

        A row per second is WRITTEN AND KEPT (measured 2026-12-08: the pane used to replace the previous status row, so
        only the newest second survived and the history of rate / ETA / frame was gone after the run). What keeps it
        bounded is `LOG_STATUS_ROWS_KEPT` (ten minutes of seconds): once that many status rows live in the pane the OLDEST
        is dropped as the newest is appended, so a 10-hour render keeps its last ten minutes, not 36 000 rows. The events above
        them are never touched - only rows this method wrote are candidates, tracked in `_log_status_rows`.

        The console's layout cost is the same as the old replace-one-row version, once a second: `syncRenderConsole`
        appends when the model is a prefix of what it already sent, and dropping the oldest row HERE rewrites the
        middle of that prefix, so every second past the window is one full `set_lines` rebuild (~2.5 ms for 3000 rows,
        measured; the freeze of 2026-11-22 came from that rebuild ten times a second, not once). The row itself is
        plain default ink (`LEVEL_STATUS`): no colour, no bold, no italic - it still ranks below the accented, bold
        phases without a third colour token.

        It stops with the job, because the tick reads `_render_started_mono` - the same flag that returns the run card
        to idle. A paused pane writes nothing new: the same text is already the newest row.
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
            reused=int(getattr(self, "reused_frames", 0) or 0),
            processed=int(getattr(self, "processed_frames", 0) or 0),
            # The line is one of the four READERS of the queue's task state (defect 3): with `task` it states the
            # rate the processing core published there, not this tick's rounded copy.
            task=self._queue_task_state(),
        )
        if entry is None:
            return
        previous = getattr(self, "_log_status_entry", None)
        if previous is not None and previous.text == entry.text:
            return                                  # a paused pane: the same row is already on screen
        entries.append(entry)
        self._log_status_entry = entry
        kept = getattr(self, "_log_status_rows", None)
        if kept is None:
            kept = self._log_status_rows = []
        kept.append(entry)
        # One row in, one out: the window is the LAST `LOG_STATUS_ROWS_KEPT` seconds, and nothing older survives.
        while len(kept) > self.LOG_STATUS_ROWS_KEPT:
            oldest = kept.pop(0)
            for index in range(len(entries) - 1, -1, -1):
                if entries[index] is oldest:
                    del entries[index]
                    break

    def _ensure_console_theme_relay(self, console) -> None:
        """Attach one console-owned listener per LIVE console; later ticks reuse it, a rebuilt pane gets a fresh one.

        A relay whose console is gone is not reused: its C++ half died with the parent, and `parent()` on it raises.
        """
        relay = getattr(self, "_console_theme_relay", None)
        if relay is not None:
            try:
                if relay.parent() is console:
                    return
            except RuntimeError:  # the pane it was parented to has been deleted
                pass
        from sli_ui_toolkit.theme import ThemeManager

        relay = _ConsoleThemeRelay(self, console)
        ThemeManager.get_instance().theme_changed.connect(relay.refresh)
        self._console_theme_relay = relay

    def _recolour_console(self) -> None:
        """Rebuild the buffered lines with the CURRENT palette's tokens; their text and levels never change."""
        handles = getattr(self, "page_handles", None)
        logs = getattr(handles, "logs", None)
        console = getattr(logs, "renderOutput", None)
        if console is None:
            return
        entries = list(getattr(self, "renderLogLines", None) or [])
        # The full-rebuild path the replace branch of `syncRenderConsole` already uses - only the tokens are new.
        console.set_lines(self._console_lines(entries))
        self._console_sent_entries = entries

    def _trim_log_model(self) -> list:
        """Keep the newest `LOG_LINES_KEPT` lines; answers the model's entries (a trim breaks the prefix the incremental
        path relies on, so the sent cache is dropped WITH it: one full rebuild per window, not one per tick)."""
        entries = list(getattr(self, "renderLogLines", None) or [])
        dropped = len(entries) - self.LOG_LINES_KEPT
        if dropped > 0:
            del entries[:dropped]
            self.renderLogLines = entries
            self._console_sent_entries = []
        return entries

    def syncRenderConsole(self) -> None:
        """Push the render log into the console INCREMENTALLY.

        `updateProcessTab` runs on the update thread's 100 ms clock, and the old body re-set the whole accumulated log on
        every tick. The toolkit console re-wraps what it is given, so the cost grew with the log: after a couple of
        minutes a single tick took longer than the tick interval and the GUI thread never returned to the event loop -
        the window froze with the render still going and stayed pegged at ~80 % CPU afterwards (py-spy: setPlainText ->
        set_lines -> _wrap_line, user 2026-11-22).

        Append what is new, and rebuild only when the log was replaced (a new render, a reset): the prefix check makes
        that decision O(1) on the common path.
        """
        console = self.page_handles.logs.renderOutput
        self._ensure_console_theme_relay(console)
        entries = list(self.renderLogLines or [])
        # THE MODEL IS BOUNDED, and the bound is applied before the prefix check so the common path stays incremental.
        entries = self._trim_log_model()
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
    def _console_lines(entries) -> "list[ConsoleLine]":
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
        from sli_ui_toolkit.widgets import ConsoleLine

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
                # Ambient, not an event: the curated progress row is plain default ink (no colour, no bold, no
                # italic), so the phases (accent, bold) keep their rank without a third colour token or emphasis.
                lines.append(ConsoleLine(text))
            else:
                lines.append(ConsoleLine(text))
        return lines

    def updateProcessTab(self):
        """The panel's 100 ms tick: progress, log, FPS/ETA/status - and the pane's owners.

        It runs ON THE GUI THREAD: the tick is a plain-callable connection (the page is not a `QObject`), and PySide
        queues such a delivery to the thread that owns the `QApplication` - measured, and pinned by
        `tests/test_preview_state_tick.py::test_the_tick_body_runs_on_the_gui_thread`. That is the licence for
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
        # The transport sync ends in the one state push; defer it for this tick so held progress lands first and one
        # tick still causes ONE push (the explicit publish below is the tick's single one).
        pushes_before = int(self.__dict__.get("_preview_state_push_serial", 0))
        self._preview_state_push_deferred = True
        try:
            pushed_during_sync = self._sync_preview_transport()
        finally:
            self._preview_state_push_deferred = False
        self._refresh_held_progress()
        # A HELD pane has this one clock: the moment a press parked on (its dark plate) must come back by itself once
        # the render has produced it - nothing else would ever read the block again (`_reask_parked_moment`).
        self._reask_parked_moment()
        # The bottom bar reads `PreviewState`, and the state used to be pushed ONLY when a frame was painted - so a
        # paused pane froze the produced band and the thumb at the last frame while the renderer kept producing
        # (measured 2026-11-25). The tick is the only clock a paused pane has, and `Controller._emit` drops an unchanged state, so
        # this costs nothing until a number actually moves.
        pushed_by_serial = int(self.__dict__.get("_preview_state_push_serial", 0)) != pushes_before
        if not pushed_during_sync and not pushed_by_serial:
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
            # the two can never disagree (measured 2026-12-02). A direct write here would also
            # survive the end of a job (`renderTextOutputList` does) and re-state a finished frame after the card has
            # gone back to 0 - the exact stale bar this merge removes.
            self.syncRenderConsole()
            try:
                options = getattr(self, "currentRenderOptions", None)
                if options is not None and self.max_value:
                    # ONE write for the one task (defect 3): the fraction AND the core's rate/remaining time, so the
                    # row, the card and the log read `JobState` instead of each keeping a rounded copy. This is the
                    # GUI tick, the only thread that may move the pane's current row (`follow_current_task`).
                    self.parent.renderQueue.update_progress(
                        options, self.currentFrame / max(1, self.max_value),
                        fps=self.fps_value, eta_seconds=getattr(self, "eta_seconds", None))
                    self.refreshQueueRows()
            except Exception:
                pass

        # The pane's run card takes the numbers `_sync_render_status` just wrote (`currentFrame`/`max_value`/`fps`/
        # `eta`/`status`), and is repainted only when one moved (see `_update_run_card`). It stands OUTSIDE the console
        # guard above on purpose: `renderTextOutputList` survives the end of a job, so it cannot tell "rendering" from
        # "finished"; the render clock can, and that is what returns the card to its idle state instead of freezing the
        # last job's numbers on screen.
        self._update_run_card()
        # The VIDEO's own state rides the same tick, change-only (level 2): `preview: video run=... job=... row=...`.
        self._note_video_state()
        # The plan card rides the same tick: the option signals already schedule a repaint, and this catches a change
        # that arrived without one (a programmatic combo reset while a job runs). It is a compare of the facts the pane
        # already holds, so an idle second paints nothing.
        self._update_pipeline_ribbon()
        # The pane's compact queue card mirrors the model on the same clock: a row added by the window's own Add
        # button (outside this glue) lands there within one tick, and an unchanged queue costs one list compare.
        self._sync_queue_preview()

    def build_command(self, renderOptions: RenderOptions, preflight_extra_frames: int = 0):
        """The backend command for one job.

        The assembly lives in `src/render/render_command.py` (P3 of the seam plan): it is a function of the options and the
        settings, so the command can be asked for without a window. This method only supplies this tab's two pieces of
        state - the settings store and the overwrite answer - plus the queue's extra frames sharing this engine.

        Pending widget edits captured at render start (`_render_pending_settings`, GUI-thread snapshot) overlay the
        store for this command, so selecting Fast / changing a render setting in the Process page is what the job
        runs even before the Settings page's Apply. The store/file are not written by this path.
        """
        from ...render.render_command import with_pending

        return build_render_command(
            renderOptions,
            with_pending(self.settings, getattr(self, "_render_pending_settings", None)),
            is_overwrite=self.isOverwrite,
            paths=self._render_paths(),
            preflight_extra_frames=preflight_extra_frames,
        )

    def _render_paths(self):
        """The install's paths plus THIS pane's display block, which no constant can know.

        `render_command.app_paths()` stays free of the pane (it is importable without a window); the block's name comes
        from the pid like the paused flag's, and its box from the block actually allocated, so the command's
        `--display_size` and the segment can never disagree.
        """
        from dataclasses import replace

        from ...render.render_command import app_paths

        box = getattr(self, "_display_box", None) or DEFAULT_DISPLAY_BOX
        width, height = int(box[0]), int(box[1])
        return replace(
            app_paths(),
            display_state_id=DISPLAY_STATE_SHARED_MEMORY_ID,
            display_size=f"{width}x{height}",
            seek_state_id=SEEK_STATE_SHARED_MEMORY_ID,
            display_box_id=DISPLAY_BOX_SHARED_MEMORY_ID,
            status_state_id=STATUS_STATE_SHARED_MEMORY_ID,
        )


#: The five stage-card model combos and the settings key each remembers its raw English label in. The order is the
#: stage order the cards are built in; `populateModels`, `retranslateModels` and `QConnect` all walk this one table.
#: Declared at the end of the file: the preview ownership allowlist pins line numbers of the earlier fields/descriptors.
STAGE_MODEL_COMBO_KEYS: tuple[tuple[str, str], ...] = (
    ("interpolateModelComboBox", "last_interpolate_model"),
    ("decompressModelComboBox", "last_decompress_model"),
    ("denoiseModelComboBox", "last_denoise_model"),
    ("deblurModelComboBox", "last_deblur_model"),
    ("upscaleModelComboBox", "last_upscale_model"),
)


def _stage_model_combos(general):
    """`[(combo, settings_key)]` for the combos this page actually has (a harness stand-in may omit some)."""
    return [(combo, key) for attr, key in STAGE_MODEL_COMBO_KEYS
            for combo in (getattr(general, attr, None),) if combo is not None]


def _find_stage_model_index(combo, label: str) -> int:
    """Find `label` in `combo` whether the catalogue is raw English or translated.

    Stored values are raw English catalogue labels; `getModels` hands out translated display labels under RU. Trying the
    label itself, its raw form and the displayed form of each resolves both directions without writing anything.
    """
    if not label:
        return -1
    from ...models import ModelHandler

    candidates = [label]
    raw = getattr(ModelHandler, "raw_model_label", None)
    if callable(raw):
        try:
            raw_label = raw(label)
        except Exception:
            raw_label = label
        if raw_label and raw_label not in candidates:
            candidates.append(raw_label)
    display = getattr(ModelHandler, "display_model_label", None)
    if callable(display):
        for source in list(candidates):
            try:
                shown = display(source)
            except Exception:
                continue
            if shown and shown not in candidates:
                candidates.append(shown)
    for candidate in candidates:
        index = combo.findText(candidate)
        if index >= 0:
            return index
    return -1


def _raw_stage_model_label(text: str) -> str:
    """Reverse a displayed model label to its raw English catalogue label, identity fallback."""
    if not text:
        return ""
    from ...models import ModelHandler

    raw = getattr(ModelHandler, "raw_model_label", None)
    if not callable(raw):
        return text
    try:
        return str(raw(text)) or text
    except Exception:
        return text

#: Semantic JSON-pack key for the overwrite sentence; the public ``OVERWRITE_QUESTION`` constant stays the English
#: sentence that control verbs carry back in their refusal payload. Kept at module end to preserve the pinned
#: preview-ownership line numbers above.
_OVERWRITE_QUESTION_KEY = "ui.queue.overwrite_question"
