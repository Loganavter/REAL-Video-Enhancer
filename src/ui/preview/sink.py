"""One picture, one presenter: the pane's sink.

Why this module exists (owner, 2026-12-02: *"Так это всё элементы одной системы - показать на экране изображение,
почему мы не сделаем нормальную архитектуру и ебёмся с какими-то таблицами?"*). The pane grew five producers - the
render's display feed, the preview's live tail, the queue item's decoder, the finished file's decoder - and each of them
decided for itself whether it may paint. Every wave of fixes added a flag to that decision, and the failure mode when no
flag agreed was the worst one: an EMPTY pane with a render running.

This module is the one place a picture reaches the pane. A producer does not decide: it hands over a picture and names
itself. The sink:

* **asks the policy once** (`active_source`) - the page maps its owner decision (`preview.owner.owner_of`) onto the four
  source names, so the table stops being consulted by every painter;
* **refuses a non-active source** and counts the refusal, so a late production is visible in a log line instead of a
  mystery flash;
* **refuses a picture from another epoch** - the frame brings its own `FrameRef.serial`; the sink compares it with the
  page's current serial through the callable the page passes in. The decision is the frame's number, not the pane's
  memory of what it saw last;
* **never empties the pane by accident** - it holds the last picture; `clear()` is the only emptying, and only the page's
  explicit "nothing to show" calls it;
* **guarantees a fallback**: when the active source has produced nothing yet (the engine is still loading, the seek
  publish failed, a block never attached), `ensure_poster()` decodes frame 0 of the source locally, off the GUI thread,
  and shows it. A picture, or the last picture - never nothing, while a render is alive.

The sink is deliberately small and belongs to `src/ui/preview/` (PREVIEWER_RULES.md §9: a new function that decides what
to show goes here, not into `ProcessTab`); the page passes the pane-API commit callable, so the QImage path and the YUV
planes path both flow through the same decision without duplicating it.
"""

from __future__ import annotations

import os
import time
from typing import Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal
from PySide6.QtGui import QImage

from ..video import telemetry
from .frame import FrameRef

#: The four real producers, plus the local poster the sink itself supplies.
FEED = "feed"
TAIL = "tail"
QUEUE = "queue"
FILE = "file"
POSTER = "poster"

SOURCES = (FEED, TAIL, QUEUE, FILE)


class _PosterSignals(QObject):
    """The decode worker's hop back to the GUI thread: one signal, emitted from the pool thread."""

    ready = Signal(object)


class _PosterDecode(QRunnable):
    """One frame-0 decode on the pool: never on the GUI thread that paints."""

    def __init__(self, provider, path: str, signals: _PosterSignals) -> None:
        super().__init__()
        self._provider = provider
        self._path = path
        self._signals = signals

    def run(self) -> None:  # pragma: no cover - the provider is the glue's, exercised live
        try:
            frame = self._provider(self._path)
        except Exception:
            frame = None
        self._signals.ready.emit(frame)


class PreviewSink(QObject):
    """The pane's only presenter: policy, hold, and the poster fallback.

    ``active_source`` is a callable returning one of :data:`SOURCES` or ``None`` ("nobody may present now"). The page
    maps `owner_of(page).kind` onto it. ``current_serial`` is the page's current job/seek epoch, the callable the sink
    compares each frame's passport against; a sink built without one keeps the pre-passport behaviour (duck-typed
    harness hosts that have no epoch). ``commit`` is the pane-API callable for one picture: ``commit(moment, image,
    generation)``. It is the page's, so the sink never learns about result registers or plane layouts.
    """

    #: How long the active source may produce nothing before the local poster is decoded.
    POSTER_AFTER_S = 1.0

    def __init__(self, *, active_source: Callable[[], str | None], commit: Callable[..., None],
                 current_serial: Callable[[], int] | None = None,
                 poster_commit: Callable[[QImage, int], None] | None = None,
                 poster_provider: Callable[[str], QImage | None] | None = None,
                 decode_runner: Callable[[object], None] | None = None,
                 refusal_reason: Callable[[], str | None] | None = None,
                 parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._active_source = active_source
        self._current_serial = current_serial
        self._commit = commit
        #: The page names WHY a source is currently refused (`"panning"`, else `None` for "not this source"). The
        #: refusal itself is still the policy's; this only gives the ONE `sink drop` line a reason field, so a
        #: gesture stand-down needs no second logger or second counter in the host (review 2026-12-04 §4.3b).
        self._refusal_reason = refusal_reason
        self._poster_commit = poster_commit
        self._poster_provider = poster_provider
        #: How a decode is dispatched. The app uses the global thread pool; a test injects its own so no Qt thread
        #: outlives the test (a pool thread emitting into a torn-down sink is a segfault, measured 2026-12-02).
        self._runner = decode_runner or (lambda runnable: QThreadPool.globalInstance().start(runnable))
        self._current_source: str | None = None
        self._generation = 0
        self._dropped: dict[str, int] = {}
        #: (source, active) pairs already reported: one line per change, never per frame.
        self._logged_drops: set[tuple] = set()
        self._poster_path: str | None = None
        self._poster_at = 0.0
        self._poster_frame: QImage | None = None
        self._poster_pending = False
        #: Paths whose local frame-0 decode came back empty. An empty answer leaves `_poster_at` untouched, so without
        #: this record the next GUI tick (33 ms) would dispatch the same hopeless decode again - about 10/s forever.
        #: One attempt per path; a NEW path has its own attempt and starts its own time window below.
        self._poster_failed: set[str] = set()
        #: An explicit `clear()` wins over a decode already in flight: a late poster must not paint the empty field.
        self._cleared = False
        self._poster_signals = _PosterSignals()
        self._poster_signals.ready.connect(self._on_poster)

    # -- the decision -------------------------------------------------------------------------------

    def active_source(self) -> str | None:
        try:
            source = self._active_source()
        except Exception:
            source = None
        # PERMANENT: one line per CHANGE of who may paint (owner, 2026-12-02: full logging, always on). Emitted HERE
        # because the sink is the presenter and its telemetry path is the one every producer already reaches.
        if source != getattr(self, "_last_active_source", "unset"):
            self._last_active_source = source
            telemetry.event("pane owner", source=source or "-")
        return source

    def set_refusal_reason(self, reason: Callable[[], str | None] | None) -> None:
        """Wire the page's named refusal reason once (the page owns the wiring, the sink owns the decision)."""
        self._refusal_reason = reason

    def _refuse(self, source: str, active: str | None) -> None:
        """The ONE counter and the ONE `sink drop` line for a source the policy did not name.

        `why` comes from the page's reason callable, so a gesture stand-down is named without a second logger. One
        line per (source, active, why) CHANGE: 24 fps of refusals must not drown the decision that matters.
        """
        self._dropped[source] = self._dropped.get(source, 0) + 1
        why = None
        reason = self._refusal_reason
        if callable(reason):
            try:
                why = reason()
            except Exception:
                why = None
        why = str(why or "source")
        key = (source, active, why)
        if key not in self._logged_drops:
            self._logged_drops.add(key)
            telemetry.event("sink drop", source=source, active=active or "-", why=why,
                            total=self._dropped[source])

    def accepts(self, source: str) -> bool:
        """Whether the policy names `source` right now (the ONE gate a frame path asks).

        `present` asks the same question when it paints; a producer that has non-paint work to do (side effects that
        belong to a picture, like a playhead) asks this first instead of re-deriving the owner table. A refusal is
        counted HERE as well: the display bridge asks this question before it commits, so a stand-down decided by
        the owner would otherwise be silent - the review's "the refusal must be expressed through the sink".
        """
        active = self.active_source()
        if active is not None and source == active:
            return True
        self._refuse(source, active)
        return False

    def present(self, source: str, *, frame: FrameRef,
                commit: Callable[[], None] | None = None) -> bool:
        """Hand one picture over; True when it was painted.

        Two gates, in this order: the policy must name ``source`` (the "sixth painter" guard - a producer cannot
        paint around the decision by existing), and the picture's own ``frame.serial`` must be the page's current
        epoch (a frame produced for a job/seek that has since moved cannot land here). Both refusals are counted and
        keep the held picture: no refusal ever empties the pane.
        """
        if not self.accepts(source):
            return False
        serial = int(frame.serial)
        current = self._page_serial()
        if current is not None and serial != current:
            self._dropped[source] = self._dropped.get(source, 0) + 1
            # One line per CHANGE of (source, frame serial, pane serial), never per frame: 24 fps of stale frames
            # would otherwise drown the decision that matters in a flood of identical lines.
            key = ("serial", source, serial, current)
            if key not in self._logged_drops:
                self._logged_drops.add(key)
                if telemetry.level() >= 1:
                    telemetry.event("source decision", why="serial", serial=serial, pane_serial=current)
            return False
        self._cleared = False           # a real picture supersedes an earlier explicit clear
        (commit or (lambda: self._commit(frame.pts, None, serial)))()
        self._current_source = source
        self._generation = serial
        return True

    def _page_serial(self) -> int | None:
        """The page's epoch, read only through the callable it supplied (no import, no widget, no second clock)."""
        if self._current_serial is None:
            return None                 # a host with no epoch keeps the pre-passport behaviour
        try:
            value = self._current_serial()
        except Exception:
            return None
        return None if value is None else int(value)

    def current_source(self) -> str | None:
        return self._current_source

    def dropped(self, source: str) -> int:
        """How many pictures this source offered while it was not the active one (diagnostics)."""
        return int(self._dropped.get(source, 0))

    def clear(self) -> None:
        """The page's explicit "nothing to show": the ONLY way the sink drops the held picture."""
        self._current_source = None
        self._poster_frame = None
        self._poster_path = None
        self._poster_pending = False
        self._cleared = True            # a late decode must not paint what was explicitly emptied

    def hold(self) -> None:
        """Keep the last picture. Present for symmetry: the pane already refuses-to-clear on a bad picture."""
        return

    # -- the fallback -------------------------------------------------------------------------------

    def ensure_poster(self, path: str, *, generation: int = 0) -> None:
        """When nothing has painted yet, decode frame 0 of ``path`` locally and show it.

        Called from the page's GUI tick while a render is alive. One decode per path: the answer is cached, a missing
        path is asked once, and a picture that arrives from the active source later simply replaces the poster. A path
        whose decode came back empty is never asked again - the alternative is a local decode on every 33 ms tick.
        """
        if not path or self._poster_commit is None or self._poster_provider is None:
            return
        if self._current_source is not None:
            return                      # the real source already painted: no fallback needed
        self._cleared = False           # the page asks for the fallback again: an explicit clear is over
        self._generation = int(generation)
        if path in self._poster_failed:
            return                      # a failed decode is final for THIS path; a new path is still allowed below
        now = time.monotonic()
        if path != self._poster_path:
            self._poster_path = path
            self._poster_at = now
            self._poster_frame = None
            self._poster_pending = False
        if self._poster_frame is not None:
            self._show_poster(generation)
            return
        if self._poster_pending or now - self._poster_at < self.POSTER_AFTER_S:
            return
        self._poster_pending = True
        telemetry.event("sink poster", state="request", path=os.path.basename(str(path)))
        self._runner(_PosterDecode(self._poster_provider, path, self._poster_signals))

    def _on_poster(self, frame) -> None:
        """The worker's answer lands on the GUI thread (the signal is queued)."""
        self._poster_pending = False
        if self._cleared:
            telemetry.event("sink poster", state="dropped", why="cleared")
            return                      # the pane was explicitly emptied while the decode ran
        if not isinstance(frame, QImage) or frame.isNull():
            self._poster_frame = None
            failed = self._poster_path
            if failed is not None and failed not in self._poster_failed:
                self._poster_failed.add(failed)
                telemetry.event("sink poster", state="empty")   # once per path, not once per GUI tick
            return
        self._poster_frame = frame
        self._show_poster(self._generation)

    def _show_poster(self, generation: int) -> None:
        """Paint the fallback; its passport's serial IS the generation the page passed, never a second counter.

        The poster keeps its own commit (the owner table never names POSTER, so `present`'s policy gate would refuse
        it), but it is minted like every other picture: one identity, one source name, one epoch.
        """
        frame = self._poster_frame
        if self._cleared or frame is None or self._current_source is not None or self._poster_commit is None:
            return
        passport = FrameRef(source=POSTER, serial=generation, pts=0.0, index=0)
        self._poster_commit(frame, passport.serial)
        self._current_source = passport.source
        telemetry.event("sink poster", state="painted", generation=passport.serial)
