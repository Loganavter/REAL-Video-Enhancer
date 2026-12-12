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

The sink is deliberately small and belongs to `src/preview/`: a new function that decides what to show goes here, in
the one presenter, not into `ProcessTab`; the page passes the pane-API commit callable, so the QImage path and the YUV
planes path both flow through the same decision without duplicating it.
"""

from __future__ import annotations

import os
import time
from typing import Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal
from PySide6.QtGui import QImage

from . import decision
from .transport import telemetry
from .frame import FrameRef
from .frame_key import FrameKey, next_instance_id

#: The four real producers, plus the local poster the sink itself supplies.
FEED = "feed"
TAIL = "tail"
QUEUE = "queue"
FILE = "file"
POSTER = "poster"

SOURCES = (FEED, TAIL, QUEUE, FILE)

#: The default provenance of a picture that does not carry an explicit ``origin`` attribute (the page's funnel still
#: builds the `FrameRef`, so until it declares the fact in W3 the sink falls back to the conservative RESULT fence:
#: an un-declared picture is judged by the generation it carries, never waved through). A DECLARED origin that is not
#: INPUT/RESULT is never defaulted - it is refused, fail closed. A producer that declares its instance stamps the
#: picture `origin=INPUT` explicitly; those frames are admitted by identity alone.
_ORIGIN_BY_SOURCE = {FEED: "RESULT", TAIL: "RESULT", QUEUE: "RESULT", FILE: "RESULT", POSTER: "INPUT"}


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
                 decide: Callable[[object], object] | None = None,
                 parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._active_source = active_source
        self._current_serial = current_serial
        self._commit = commit
        #: THE comparison, supplied by the page: it takes a `decision.Picture` (the triple the frame carries) and
        #: answers a `decision.Verdict`. When it is absent the sink builds the same snapshot from `active_source` and
        #: `current_serial` - a hand-wired harness sink keeps working, and it is still the ONE function that decides.
        self._decide = decide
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
        #: The epoch the poster was REQUESTED in, captured before the picture exists (the recon's B row). A cached
        #: frame decoded for one epoch must never be re-committed under another: `_show_poster` uses this number, not
        #: the page's current one (`producer-surface.md` §D, the poster's identity at birth).
        self._poster_epoch: int | None = None
        #: Paths whose local frame-0 decode came back empty. An empty answer leaves `_poster_at` untouched, so without
        #: this record the next GUI tick (33 ms) would dispatch the same hopeless decode again - about 10/s forever.
        #: One attempt per (path, epoch): a NEW path - or the SAME path in a new epoch - has its own attempt.
        self._poster_failed: set[tuple[str, int]] = set()
        #: An explicit `clear()` wins over a decode already in flight: a late poster must not paint the empty field.
        self._cleared = False
        #: The last ACCEPTED picture's passport. It is the sink's own record of what it holds, so an epoch change can
        #: ask whether the held content still belongs to the pane's source instead of trusting a bare source name.
        self._held: FrameRef | None = None
        #: The poster is a producer too: its instance id is issued here, at construction, and never changes.
        self._instance_id = next_instance_id()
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

    def _verdict(self, picture, *, name_only: bool = False):
        """The ONE comparison for this picture: the page's decision when it supplied one, else the same rules here.

        A hand-wired sink (`PreviewSink(active_source=..., current_serial=...)`, which every harness builds) gets the
        same function with a snapshot assembled from those two callables. No branch below re-ANDs the answer: the sink
        asks once and obeys.
        """
        decide = self._decide
        if callable(decide):
            try:
                return decide(picture, name_only=name_only)
            except TypeError:
                return decide(picture)      # a one-argument harness decision: the same function, no name-only seam
            except Exception:
                return decision.Verdict(False, "source", "source")
        active = self.active_source()
        serial = self._page_serial()
        state = decision.PaneState(
            painter=active,
            permitted=True,
            queue_empty=False,
            panning=False,
            epoch=int(picture.epoch) if serial is None else int(serial),
            moment=None,
            half_frame=0.0,
            paused=False,
            seek_pending=False,
            seek_generation=None,
            names_seek=False,
            pair_required=False,
        )
        return decision.may_paint(picture, state)

    def _refuse(self, source: str, verdict, picture=None) -> None:
        """The ONE counter and the ONE refusal line for a picture the comparison refused.

        The reason is the verdict's own CODE, so the gesture (`panning`), the empty field (`queue-empty`) and a stale
        epoch are named by the site that decided them - never re-derived from a second page callable. One line per
        (source, active, why) CHANGE: 24 fps of refusals must not drown the decision that matters.
        """
        self._dropped[source] = self._dropped.get(source, 0) + 1
        why = str(getattr(verdict, "code", None) or "source")
        if why == "epoch":
            # The passport's own line, kept byte-for-byte: the frame's number against the pane's.
            serial = int(getattr(picture, "epoch", 0) or 0)
            current = self._page_serial()
            key = ("serial", source, serial, current)
            if key not in self._logged_drops:
                self._logged_drops.add(key)
                if telemetry.level() >= 1:
                    telemetry.event("source decision", why="serial", serial=serial, pane_serial=current)
            return
        key = (source, self.active_source(), why)
        if key not in self._logged_drops:
            self._logged_drops.add(key)
            telemetry.event("sink drop", source=source, active=key[1] or "-", why=why,
                            total=self._dropped[source])

    def accepts(self, source: str) -> bool:
        """Whether the ONE comparison admits a picture of `source` right now (a non-paint producer's question).

        `present` asks the same function when it paints; a producer that has non-paint work to do (side effects that
        belong to a picture, like a playhead) asks this first instead of re-deriving the owner table. The default
        picture carries the page's current epoch, so only the source/permission/field rules can refuse it - this is a
        name question, not a picture's identity.
        """
        serial = self._page_serial()
        verdict = self._verdict(decision.Picture(source=source, epoch=0 if serial is None else int(serial)),
                                name_only=True)
        if verdict.paint:
            return True
        self._refuse(source, verdict)
        return False

    def refuse(self, source: str, verdict) -> None:
        """Report a refusal another site decided with this presenter's ONE comparison (no second rule here)."""
        self._refuse(source, verdict)

    @staticmethod
    def _origin_of(frame, source: str) -> str | None:
        """The picture's declared origin, or the producer's default; ``None`` means UNKNOWN (fail closed)."""
        declared = getattr(frame, "origin", None)
        if declared is None:
            return _ORIGIN_BY_SOURCE.get(source)
        try:
            return str(declared).upper()
        except Exception:
            return None

    def present(self, source: str, *, frame: FrameRef,
                commit: Callable[[], None] | None = None) -> bool:
        """Hand one picture over; True when the one comparison admitted it.

        The picture travels with its identity - a `FrameKey(source, instance, moment)` - and a declared ORIGIN.
        An INPUT picture is gated on identity alone: its epoch is meaningless and is written as the pane's CURRENT
        generation for the record, never read as a fence (the 2026-12-12 killed-pass regression). A RESULT is gated
        on the epoch it was produced in and on the instance that produced it. An origin that is neither is refused.
        A refusal is counted and keeps the held picture: no refusal ever empties the pane.
        """
        origin = self._origin_of(frame, source)
        if origin not in ("INPUT", "RESULT"):
            self._refuse(source, decision.Verdict(False, "origin", "unknown origin"), frame)
            return False
        instance = getattr(frame, "instance_id", None)
        key = FrameKey(source=source,
                       instance=0 if instance is None else int(instance),
                       moment=frame.pts)
        serial = int(frame.serial) if frame.serial is not None else 0
        current = self._page_serial()
        # An INPUT picture's epoch is a RECORD, not a gate: the pane's current one. A RESULT's is its own.
        effective = serial if origin == "RESULT" else (current if current is not None else serial)
        picture = decision.Picture(source=source, epoch=effective, moment=key.moment,
                                   seek_answer=getattr(frame, "seek_answer", None))
        verdict = self._verdict(picture)
        if getattr(verdict, "code", None) == "epoch":
            # An epoch refusal still reconciles the held picture: a new job's first picture proves what the old
            # content was, and a picture of another file must not be held as "there is a picture".
            self._reconcile_held(frame)
        if not verdict.paint:
            self._refuse(source, verdict, picture)
            return False
        self._reconcile_held(frame)
        self._cleared = False           # a real picture supersedes an earlier explicit clear
        (commit or (lambda: self._commit(key.moment, None, effective)))()
        self._current_source = source
        self._generation = effective
        self._held = frame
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

    # -- the held picture's sticky identity ----------------------------------------------------------

    def _reconcile_held(self, incoming: FrameRef | None = None) -> None:
        """An epoch change keeps the held picture ONLY while its content belongs to the pane's current source.

        A seek mints a new epoch for the SAME file, so the picture on screen is still that file's until the answer
        lands - it must survive, or every press would blank the pane. A new job mints a new epoch for another file (or
        another source), and the previous picture must NOT be held as "there is a picture": it kept the poster
        fallback off and let the sink report a painter whose content belongs to a job that ended.

        "Established" = the same source name now, and - for the file-backed producers, whose name alone does not
        identify a file - the same `path_key` as the incoming picture. With no incoming picture to prove the content,
        a file-backed held picture FAILS CLOSED: it is dropped, and the poster may paint the current source.
        """
        if self._current_source is None or self._held is None:
            return
        current = self._page_serial()
        if current is None or int(current) == int(self._generation):
            return                      # the epoch did not move: the held picture is this epoch's
        held = self._held
        if self.active_source() != self._current_source:
            self._drop_held("source")
            return
        if held.path_key is None:
            return                      # feed/tail: the source NAME is the content identity
        if incoming is None:
            self._drop_held("unproven")
            return
        if getattr(incoming, "path_key", None) != held.path_key:
            self._drop_held("path")

    def _drop_held(self, why: str) -> None:
        """Forget the held picture: nothing may keep presenting a content this source cannot own (fail closed)."""
        telemetry.event("sink hold", state="dropped", why=why)
        self._current_source = None
        self._held = None

    def dropped(self, source: str) -> int:
        """How many pictures this source offered while it was not the active one (diagnostics)."""
        return int(self._dropped.get(source, 0))

    def clear(self) -> None:
        """The page's explicit "nothing to show": the ONLY way the sink drops the held picture."""
        self._current_source = None
        self._held = None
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
        # A held picture that the current epoch/source cannot own is not this source's picture: drop it BEFORE the
        # "already painted" check, or a finished file from the previous job blocks the poster forever (D1's
        # consequence, sticky content identity).
        self._reconcile_held(None)
        if self._current_source == POSTER and self._poster_epoch != int(generation):
            # The poster is a held picture too: decoded in an older epoch it must not stand as this one's painter.
            telemetry.event("sink poster", state="dropped", why="epoch")
            self._current_source = None
            self._poster_frame = None
        if self._current_source is not None:
            return                      # the real source already painted: no fallback needed
        self._cleared = False           # the page asks for the fallback again: an explicit clear is over
        epoch = int(generation)
        key = (str(path), epoch)
        if key in self._poster_failed:
            return                      # a failed decode is final for THIS path IN THIS epoch; a new one still tries
        now = time.monotonic()
        if path != self._poster_path or epoch != self._poster_epoch:
            # A new path - or the same path in a new epoch - needs its own answer: the cached frame belongs to the
            # epoch it was decoded in and must not be re-committed under a newer number.
            self._poster_path = path
            self._poster_epoch = epoch
            self._poster_at = now
            self._poster_frame = None
            self._poster_pending = False
        if self._poster_frame is not None:
            self._show_poster(self._poster_epoch)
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
            key = (str(failed), int(self._poster_epoch or 0)) if failed is not None else None
            if key is not None and key not in self._poster_failed:
                self._poster_failed.add(key)
                telemetry.event("sink poster", state="empty")   # once per path per epoch, not once per GUI tick
            return
        self._poster_frame = frame
        self._show_poster(self._poster_epoch)

    def _show_poster(self, generation: int) -> None:
        """Paint the fallback; its passport's serial IS the generation the page passed, never a second counter.

        The poster keeps its own commit (the owner table never names POSTER, so `present`'s policy gate would refuse
        it), but it is minted like every other picture: one identity, one source name, one epoch.
        """
        frame = self._poster_frame
        if self._cleared or frame is None or self._current_source is not None or self._poster_commit is None:
            return
        if generation is None or (self._page_serial() is not None and int(generation) != int(self._page_serial())):
            # The poster was decoded for an epoch the pane has left: showing it would put an older picture under the
            # current number. Fail closed - the next `ensure_poster` of THIS epoch decodes its own frame.
            telemetry.event("sink poster", state="dropped", why="epoch")
            return
        passport = FrameRef(source=POSTER, serial=int(generation), seq=self._instance_id, pts=0.0, index=0)
        self._poster_commit(frame, passport.serial)
        self._current_source = passport.source
        telemetry.event("sink poster", state="painted", generation=passport.serial)
