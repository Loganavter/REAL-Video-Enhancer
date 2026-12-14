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
* **refuses a picture from another epoch** - the frame brings its own `FrameRef.serial`, origin and producing instance;
  the sink hands those to `arbiter.decide_frame` as named facts and follows the one verdict. The decision is the
  frame's own declaration, not the pane's memory of what it saw last (phase 6a);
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

from . import arbiter, decision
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

#: The conservative fence for a picture whose producer did not DECLARE an origin. The funnel now carries a declared
#: `origin` on the `FrameRef` (phase 6a), but a picture that arrives without one is still judged by the generation it
#: carries, never waved through as INPUT. A DECLARED origin that is not INPUT/RESULT is never defaulted - it is
#: refused, fail closed. A producer that declares its instance stamps the picture `origin=INPUT` explicitly; those
#: frames are admitted by identity alone. The refusal line prints `origin=-` for the undeclared case.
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
                 decide_frame: Callable[[dict], object] | None = None,
                 parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._active_source = active_source
        self._current_serial = current_serial
        self._commit = commit
        #: The page's older comparison, kept for `accepts()` (a NAME question) and read in `_frame_facts` as the
        #: transport facts (gesture, empty field, hold, moment). For a PICTURE the arbiter below is the one decision;
        #: this verdict never paints or refuses on its own. A hand-wired sink with no `decide` keeps working.
        self._decide = decide
        #: THE frame decision: `present` builds the ten named facts and asks the arbiter's `decide_frame`. A caller
        #: may inject the same one-argument callable (a spy proves the wiring, a harness pins a verdict); absent, the
        #: module is looked up at call time so a monkeypatch of `arbiter.decide_frame` is the wiring, not a copy of it.
        self._decide_frame = decide_frame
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

    def _refuse(self, source: str, verdict, picture=None, *, origin=None) -> None:
        """The ONE counter and the ONE refusal line for a picture the arbiter refused.

        This is now a FORMATTER, not a decision: the winner and code came from `arbiter.decide_frame`. The reason is
        the verdict's own CODE, so the gesture (`panning`), the empty field (`queue-empty`) and the RESULT epoch fence
        are named by the table that decided them - never re-derived from a second page callable. The declared ORIGIN
        is printed too: an undeclared picture says `origin=-`, so the line names which fence ran. One line per
        (source, active, why) CHANGE: 24 fps of refusals must not drown the decision that matters.
        """
        self._dropped[source] = self._dropped.get(source, 0) + 1
        why = str(getattr(verdict, "code", None) or "source")
        shown_origin = "-" if origin is None else str(origin)
        if why == "epoch":
            # The passport's own line, kept byte-for-byte: the frame's number against the pane's.
            serial = int(getattr(picture, "epoch", 0) or 0)
            current = self._page_serial()
            key = ("serial", source, serial, current)
            if key not in self._logged_drops:
                self._logged_drops.add(key)
                if telemetry.level() >= 1:
                    telemetry.event("source decision", why="serial", serial=serial, pane_serial=current,
                                    origin=shown_origin)
            return
        key = (source, self.active_source(), why)
        if key not in self._logged_drops:
            self._logged_drops.add(key)
            telemetry.event("sink drop", source=source, active=key[1] or "-", why=why,
                            total=self._dropped[source], origin=shown_origin)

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

    def _frame_facts(self, source: str, frame: FrameRef, picture, *, origin: str,
                     current: int | None) -> dict:
        """The ten named inputs `arbiter.decide_frame` reads - no fact derived from another fact's NAME.

        `painter` is the page's active source. `instance_matches` starts from the name the pane owns and, when both
        sides declare one, from the producing instance against the last ACCEPTED picture's. Instance ids are issued
        monotonically and never reused (`frame_key.next_instance_id`), so a LOWER id is a superseded producer and a
        HIGHER id is its successor: a replacement decoder must paint over the held picture, while a queued frame from
        the decoder it replaced is refused. `epoch_matches` is a RESULT's serial against the page's epoch; for INPUT
        the epoch is written as a record and never read as a fence.

        The page's existing `decide` (when a host supplied one) is read here as the TRANSPORT facts - gesture, empty
        field, source, epoch, moment - so a pan named by the page still reaches the ONE arbiter as a FACT, not as a
        second verdict. The arbiter, not this reader, decides what those facts mean.
        """
        active = self.active_source()
        instance = getattr(frame, "instance_id", None)
        held = self._held
        held_instance = getattr(held, "instance_id", None) if held is not None else None
        source_ok = source == active
        # Ids grow with every construction and are never reused, so `>=` accepts the successor that replaced the
        # held picture while still refusing the queued frame of an older, superseded producer (`<`).
        instance_ok = source_ok and (instance is None or held_instance is None
                                     or int(instance) >= int(held_instance))
        epoch_ok = ((current is None or int(picture.epoch) == int(current))
                    if origin == "RESULT" else True)
        facts = {
            "painter": active,
            "tab_changed": False,        # the pane owns no tab-change fact; the funnel filters a changed tab
            "instance_matches": instance_ok,
            "origin": origin,
            "epoch_matches": epoch_ok,
            "queue_empty": False,        # the funnel's empty-field gate returns before a picture reaches here
            "panning": False,
            "moment_behind": False,
            "answers_seek": getattr(frame, "seek_answer", None) is not None,
            "source": source,
        }
        decide = self._decide
        if callable(decide):
            try:
                old = decide(picture)
            except Exception:
                old = None
            if old is not None and not bool(getattr(old, "paint", True)):
                code = getattr(old, "code", None)
                if code == "panning":
                    facts["panning"] = True
                elif code == "queue-empty":
                    facts["queue_empty"] = True
                elif code == "source":
                    facts["instance_matches"] = False
                elif code == "epoch":
                    facts["epoch_matches"] = False
                elif code in ("seek", "held", "moment"):
                    # The transport's hold and the pane's moment rule have no row of their own in the frame table;
                    # they travel through `moment-behind` (the frame behind the one on screen, answering no open ask).
                    facts["moment_behind"] = True
                    facts["answers_seek"] = False
        return facts

    def _frame_verdict(self, facts: dict):
        """The ONE frame decision: an injected spy/harness callable, else `arbiter.decide_frame` itself.

        The module attribute is looked up at call time, so a monkeypatch of `arbiter.decide_frame` controls this sink
        without a copy of the rule - that is the wiring the verdict test proves.
        """
        decide = self._decide_frame if self._decide_frame is not None else arbiter.decide_frame
        return decide(facts)

    def present(self, source: str, *, frame: FrameRef,
                commit: Callable[[], None] | None = None) -> bool:
        """Hand one picture to the ONE frame gate; True only when the arbiter admitted it.

        The picture travels with its identity - a `FrameKey(source, instance, moment)` - and a declared ORIGIN that
        the funnel copied from the producer. `sink.present` builds the ten facts, asks `arbiter.decide_frame` ONCE and
        follows its verdict: a refusal is formatted by `_refuse` (one line, one counter, held picture kept), an
        admission commits. No second comparison here. An INPUT picture is gated on identity alone: its epoch is
        meaningless and is written as the pane's CURRENT generation for the record (the killed-pass regression). A
        RESULT is gated on the epoch it was produced in and on the instance that produced it. An origin that is
        neither INPUT nor RESULT is refused fail-closed before the gate is asked.
        """
        declared = getattr(frame, "origin", None)
        origin = self._origin_of(frame, source)
        if origin not in ("INPUT", "RESULT"):
            self._refuse(source, decision.Verdict(False, "origin", "unknown origin"), frame,
                         origin=declared)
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
        facts = self._frame_facts(source, frame, picture, origin=origin, current=current)
        verdict = self._frame_verdict(facts)
        # ONE line for the picture the sink actually acted on: source, instance and moment identify WHICH picture,
        # the three stamped inputs say WHY (a declared origin, the producer's serial, the pane's serial), and the
        # candidates/winner name the rule that decided it. The `sink drop` / `source decision` lines below stay: they
        # are this verdict's FORMATTERS, not a second decision. Deduped on (picture, winner) at level 0.
        telemetry.arbitrate(
            f"{source} instance={instance} t={0.0 if key.moment is None else float(key.moment):.3f}",
            inputs={"origin": origin or "-", "serial": serial,
                    "pane_serial": "-" if current is None else current},
            candidates=getattr(verdict, "candidates", ()) or (),
            winner=str(getattr(verdict, "winner", "-") or "-"),
            code=str(getattr(verdict, "code", "source") or "source"))
        # The verdict IS the decision. `frame.admit` resolves to the picture's source painter; every refusal rule
        # resolves to none, so winner/painter decide whether to paint and code decides what the line names. The
        # RESULT epoch fence (`stale-result`) is the decision the sink has always printed as `why=serial`; that
        # vocabulary is a FORMATTER at this seam, never a second gate.
        code = str(getattr(verdict, "code", None) or "source")
        winner = str(getattr(verdict, "winner", "") or "")
        painter = getattr(verdict, "painter", None)
        paints = (winner == "frame.admit"
                  or (painter is not None and str(painter) not in ("", "none")))
        if not paints:
            shaped = "epoch" if code == "stale-result" else code
            if shaped == "epoch":
                # An epoch refusal still reconciles the held picture: a new job's first picture proves what the old
                # content was, and a picture of another file must not be held as "there is a picture".
                self._reconcile_held(frame)
            self._refuse(source, decision.Verdict(False, shaped, f"{code}/{winner}"), picture,
                         origin=declared)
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
            telemetry.decision_line("poster guard", ("no-pipeline", bool(path)),
                                    why="no-path-or-provider", path=path or "-",
                                    commit=int(self._poster_commit is not None),
                                    provider=int(self._poster_provider is not None))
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
            telemetry.decision_line("poster guard", ("painted", str(self._current_source)),
                                    why="real-source-painted", source=str(self._current_source),
                                    path=path, generation=int(generation))
            return                      # the real source already painted: no fallback needed
        self._cleared = False           # the page asks for the fallback again: an explicit clear is over
        epoch = int(generation)
        key = (str(path), epoch)
        if key in self._poster_failed:
            telemetry.decision_line("poster guard", ("failed", str(key)),
                                    why="decode-already-failed", path=str(key[0]), generation=key[1])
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
            telemetry.decision_line("poster guard", ("waiting", int(self._poster_pending)),
                                    why="decode-in-flight-or-grace", pending=int(self._poster_pending),
                                    path=str(path), generation=epoch)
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
            telemetry.decision_line("poster guard", ("cannot-show", int(self._cleared), frame is None,
                                                     str(self._current_source)),
                                    why="cleared-or-no-frame-or-painted",
                                    cleared=int(self._cleared), frame=int(frame is not None),
                                    source=str(self._current_source), generation=generation)
            return
        if generation is None or (self._page_serial() is not None and int(generation) != int(self._page_serial())):
            telemetry.decision_line("poster guard", ("stale-epoch", str(generation), str(self._page_serial())),
                                    why="epoch", generation=str(generation),
                                    pane_serial=str(self._page_serial()))
            # The poster was decoded for an epoch the pane has left: showing it would put an older picture under the
            # current number. Fail closed - the next `ensure_poster` of THIS epoch decodes its own frame.
            telemetry.event("sink poster", state="dropped", why="epoch")
            return
        passport = FrameRef(source=POSTER, serial=int(generation), seq=self._instance_id, pts=0.0, index=0)
        self._poster_commit(frame, passport.serial)
        self._current_source = passport.source
        telemetry.event("sink poster", state="painted", generation=passport.serial)
