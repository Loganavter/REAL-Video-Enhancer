"""The export pane's display channel: one owner for the reader, feed, box and one-frame loan.

Moved out of ``ProcessTab`` verbatim (phase 5b-2). The page used to hold eleven fields describing one block - the
reader, the feed over it, the announced box, the pending seek, and the six facts of the one-frame loan - and every
one of them had writers in the render loop, the tick, the pause toggle, the strip and the frame slot. One object now
owns those facts and the gates that read them: "is there a picture, may it be shown, did it answer the ask".

What stays on the host (``ProcessTab``) is everything this object may not own: the transport, the compare, the
queue, the job lifecycle and ``_preview_paused``. The bridge reaches the host through four accessors only -
``pane()``, ``commit(source, moment, image)``, ``paused()`` and ``pane_visible()`` - plus the
existing use cases, which remain the single writers of the facts they own. No ``ProcessTab`` import: the host is
handed in at construction, so the object is testable with a small double.
"""

from __future__ import annotations

import time

from PySide6.QtCore import QObject

from .diagnostics import log
from . import decision
from .transport.channel import (
    DEFAULT_DISPLAY_BOX,
    DISPLAY_BOX_SHARED_MEMORY_ID,
    DISPLAY_STATE_SHARED_MEMORY_ID,
    SEEK_STATE_SHARED_MEMORY_ID,
    STATUS_STATE_SHARED_MEMORY_ID,
    DisplayReader,
)
from .transport.feed import PreviewFeed
from .sink import FEED
from .use_cases import seek as seek_use_case

__all__ = ["DisplayBridge"]


class DisplayBridge(QObject):
    """The display block's owner: reader, feed, announced box, pending seek and the one-frame loan.

    ``host_backed`` is the harness seam: a minimal tab handed to an unbound ``ProcessTab`` method has its own plain
    fields, and a bridge in that mode reads and writes THOSE instead of holding a second copy. The shipped page
    constructs the normal mode in ``__init__``; nothing here imports or constructs the page.
    """

    #: How long an unanswered one-frame loan waits before it is written again.
    #:
    #: The first write is almost always the renderer's BASELINE (a render spends seconds importing and loading its
    #: engine before it attaches the seek block), and the first write AFTER it attaches is the one it acts on. The
    #: window is deliberately shorter than a person's patience and longer than a keyframe rewind (~176 ms median, 321
    #: p95 measured), so a slow answer is never doubled: the moment a picture lands, the loan is closed (`pending`) and
    #: this stops asking.
    START_LOAN_RETRY_S = 1.0

    #: The ceiling of the back-off. The repair keeps asking while the loan is unpaid (`_renew_start_loan`), because a
    #: renderer that attaches late (the recorded engine build alone is 62 s) would otherwise never see a second write
    #: after its attach-time baseline - the held pane stayed empty and a person had to press. The interval DOUBLES so
    #: the repair can never become a poll that supersedes its own answer: the measured answer is 176 ms median /
    #: 321 ms p95, far inside the first 1 s window.
    START_LOAN_RETRY_MAX_S = 8.0

    def __init__(self, host, *, host_backed: bool = False, clock=None) -> None:
        super().__init__()
        self._host = host
        self._host_backed = bool(host_backed)
        #: The monotone clock the loan's back-off reads; injectable so the renewal is a table, not a sleep.
        self._clock = clock or time.monotonic
        self._commit_fn = None
        #: Why the last `present` refused a picture, for the page's press telemetry (a refusal is not a commit).
        self._refused_stream = False
        if not self._host_backed:
            # The block the GUI allocates before the backend starts; `None` when no render has run. The attachment
            # itself stays the reader's fact, and it is one of the raw inputs `preview.owner.owner_of` reads.
            self._display = None
            # The chain over that block: the newest picture, its identity, its drop count and the seek request.
            self._feed = None
            # The box the block was allocated at; the command's `--display_size` has to name the same box.
            self._display_box = DEFAULT_DISPLAY_BOX
            self._display_box_writer = None
            self._announced_box = None
            # A paused pane may still be shown ONE frame - the one a strip press asked for.
            self._display_seek_pending = False
            # The generation the pane is waiting for (None before the first press).
            self._seek_generation = None
            # The ONE-FRAME LOAN a held pane asked for: the fraction it named and when it was last written.
            self._display_loan_fraction = None
            self._display_loan_at = 0.0
            self._display_loan_retried = False
            self._display_loan_paid = False
            self._display_loan_asks = 0

    # -- the five host accessors ---------------------------------------------------------------------

    def pane(self):
        """The widget the result is painted on; the page owns the handle."""
        return self._host.pane()

    def paused(self) -> bool:
        """Whether the transport holds a frame - read from the host, never written here."""
        getter = getattr(self._host, "paused", None)
        if callable(getter):
            return bool(getter())
        return bool(getattr(self._host, "_preview_paused", True))

    def pane_visible(self) -> bool:
        """Whether somebody is there to see the picture - the one widget fact the owner may not carry."""
        getter = getattr(self._host, "pane_visible", None)
        if callable(getter):
            return bool(getter())
        pane = getattr(getattr(getattr(self._host, "page_handles", None), "proc", None),
                       "previewLabel", None)
        try:
            return bool(pane.isVisible())
        except Exception:
            return True

    def commit(self, source: str, moment, image) -> None:
        """Hand an admitted picture to the page's one painter (the whole post-paint path stays there)."""
        commit = getattr(self._host, "commit", None)
        if callable(commit):
            return commit(source, moment, image)
        if self._commit_fn is not None:
            return self._commit_fn(source, moment, image)
        return None

    # -- state ---------------------------------------------------------------------------------------

    def _field(self, name, default=None):
        if self._host_backed:
            return getattr(self._host, name, default)
        return getattr(self, name, default)

    def _set(self, name, value) -> None:
        if self._host_backed:
            setattr(self._host, name, value)
        else:
            setattr(self, name, value)

    def _ask_holder(self):
        """The object the ask's field lives on: the host in the harness mode, this bridge otherwise (as `_field` does)."""
        return self._host if self._host_backed else self

    def chain(self):
        """The feed when there is one, else the reader - both answer the same poll/wanted/status calls."""
        return self._field("_feed") or self._field("_display")

    def installed(self) -> bool:
        """Whether the block is usable - the feed composes the reader, a hand-wired tab has the reader alone."""
        chain = self.chain()
        return chain is not None and bool(getattr(chain, "attached", False))

    def shown(self):
        """The accepted picture's `("seq", n)` identity, from the feed or from a hand-wired reader."""
        chain = self.chain()
        if chain is None:
            return None
        getter = getattr(chain, "shown", None)
        if callable(getter):
            return getter()
        return ("seq", getattr(chain, "seq", None))

    def shown_time(self):
        """The accepted picture's media time, from the feed or from a hand-wired reader."""
        chain = self.chain()
        if chain is None:
            return None
        getter = getattr(chain, "shown_time", None)
        if callable(getter):
            return getter()
        return getattr(chain, "media_time", None)

    def picture_seek_answer(self):
        """The generation the current picture answers, or None for a streaming frame."""
        chain = self.chain()
        if chain is None:
            return None
        getter = getattr(chain, "shown_seek", None)
        if callable(getter):
            return getter()
        return getattr(chain, "seek_answer", None)

    def picture_names_its_seek(self) -> bool:
        """Whether this producer can say WHICH request a picture answers at all.

        A stub reader and a backend older than the header field cannot, and there the media time is the only evidence
        there is. The real ``DisplayReader`` and ``PreviewFeed`` always can.
        """
        chain = self.chain()
        if chain is None:
            return False
        return callable(getattr(chain, "shown_seek", None)) or hasattr(chain, "seek_answer")

    def picture_answers_seek(self) -> bool:
        """Whether the picture on hand is the answer to the seek the pane asked for.

        Identity, not proximity, and it fails CLOSED: a producer that names generations can only close a seek on the
        generation it asked for, so a named streaming frame is refused even though its media time is present. The
        answer is EXACTLY the generation the pane asked for (`==`, engine rule A9) - an answer to a newer ask belongs
        to another ask, and `>=` admitted it while the engine refused it (W3).
        """
        if not self.picture_names_its_seek():
            return True                     # an older producer: a named picture is all the evidence there is
        answer = self.picture_seek_answer()
        if answer is None:
            return False                    # a streaming frame answers no request, whatever it names
        wanted = self._field("_seek_generation")
        if wanted is None:
            return True
        try:
            return int(answer) == int(wanted)
        except (TypeError, ValueError):
            return True

    # -- the block's lifetime ------------------------------------------------------------------------

    def prepare(self, box, *, pane_box=None, on_picture=None, wire_strip=None, reader_factory=None) -> None:
        """Allocate the pane's frame block (and the seek block) before the backend starts - GUI thread only.

        The GUI is the owner: the renderer attaches to this name and never creates it, so a render started without a
        window (or after it closed) pays nothing. One block per render pass; `close` releases it.
        """
        self.close()
        box = (int(box[0]), int(box[1]))
        self._set("_display_box", box)
        # A new pass starts at generation 0 of a fresh record, whatever the last render left in the readouts.
        # `reader_factory` is the host's module-level name, so a harness that fakes `ProcessTab.DisplayReader`
        # still controls the block this pass opens. The bridge imports no page module to get it.
        make_reader = reader_factory if reader_factory is not None else DisplayReader
        try:
            reader = make_reader(
                DISPLAY_STATE_SHARED_MEMORY_ID,
                box=box,
                seek_name=SEEK_STATE_SHARED_MEMORY_ID,
            )
        except Exception as exc:  # a pane that cannot allocate must not take the export down
            log(f"display: cannot allocate the pane's block ({exc}); the export runs without it")
            self._set("_display", None)
            self._set("_feed", None)
            return
        # The pane's own box, announced through its own record: the writer fits into it and answers with what the
        # allocated block really holds. Created with the state so the FIRST frame is already the right size.
        try:
            from .transport.channel import DisplayBoxWriter

            writer = DisplayBoxWriter(DISPLAY_BOX_SHARED_MEMORY_ID)
            self._set("_display_box_writer", writer)
            if writer.attached:
                announced = pane_box if pane_box is not None else box
                writer.announce(*announced)
                self._set("_announced_box", tuple(int(part) for part in announced))
            else:
                self._set("_announced_box", None)
        except Exception as exc:
            log(f"display: the announced-box record is not usable ({exc}); the block keeps its allocation size")
            self._set("_display_box_writer", None)
            self._set("_announced_box", None)
        if not reader.attached:
            log("display: the pane's block is not usable; the export runs without it")
            reader.release()
            self._set("_display", None)
            self._set("_feed", None)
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
            self._set("_display", None)
            self._set("_feed", None)
            return
        if on_picture is not None:
            feed.picture_changed.connect(on_picture)
        self._set("_display", reader)
        self._set("_feed", feed)
        if wire_strip is not None:
            wire_strip()
        log(f"display: block {DISPLAY_STATE_SHARED_MEMORY_ID} at {box[0]}x{box[1]}, "
            f"seek {SEEK_STATE_SHARED_MEMORY_ID}, status {STATUS_STATE_SHARED_MEMORY_ID}")

    def close(self) -> None:
        """Release the frame, seek and announced-box blocks; safe twice and safe when nothing was prepared."""
        announcer = self._field("_display_box_writer")
        self._set("_display_box_writer", None)
        self._set("_announced_box", None)
        if announcer is not None:
            try:
                announcer.release()
            except Exception:
                pass
        feed = self._field("_feed")
        reader = self._field("_display")
        self._set("_feed", None)
        self._set("_display", None)
        if feed is not None:
            try:
                feed.detach()           # releases the reader's two blocks
            except Exception:
                pass
        elif reader is not None:
            # A tab wired by hand (or one whose feed never attached): the reader is still the block's owner.
            try:
                reader.release()
            except Exception:
                pass
        # Whoever owns the pane next (a tail, a finished file) decides its own reach: the feed's ceiling must not
        # outlive the feed, or a live tail would accept seeks into frames nobody has written. That reach is derived
        # from the owner on the next state push (`_preview_seek_ceiling`), not pushed to the pane.

    def announce_box(self, box) -> None:
        """Publish a new pane box when it changed; one call per tick, no signal plumbing.

        The pane is a widget and knows nothing about shared memory; the tab reads its box on the clock it already runs.
        A miss of one tick is 100 ms of the old size, which is the same latency the picture itself has.
        """
        writer = self._field("_display_box_writer")
        if writer is None or not getattr(writer, "attached", False):
            return
        box = tuple(int(part) for part in box)
        if box == self._field("_announced_box"):
            return
        generation = writer.announce(*box)
        self._set("_announced_box", box)
        log(f"display: pane box {box[0]}x{box[1]} announced (generation {generation})")

    # -- the tick and the request byte ---------------------------------------------------------------

    def set_wanted(self, wanted: bool) -> None:
        """Write the renderer's request byte, through the one chain that owns the block."""
        chain = self.chain()
        if chain is None or not bool(getattr(chain, "attached", False)):
            return
        chain.set_wanted(bool(wanted))

    def poll(self) -> bool:
        """Pump the chain once; a feed emits `picture_changed` only when the sequence moved."""
        chain = self.chain()
        if chain is None or not bool(getattr(chain, "attached", False)):
            return False
        return bool(chain.poll())

    # -- one picture, one painter --------------------------------------------------------------------

    def present(self, frame=None):
        """Admit one display picture and commit it through the host, or refuse it.

        Returns None when no picture arrived (no shadow note), True when the host committed it, and False when a gate
        refused it. A HELD pane streams nothing: the picture stands where the press left it. What may paint while held
        is exactly the ONE frame a press asked for, and a pending seek paints only the picture that ANSWERS it - a
        streaming frame is not that answer, even when it names its own media time.

        All the gates are about THIS picture, read from the feed/reader this object owns. The transport, the compare,
        the queue and the job are the host's; `commit` is the one call into it.
        """
        from .transport import telemetry     # local: keep the field-write line numbers above pinned by REPORT.md
        self._refused_stream = False
        image = frame
        if image is None:
            feed = self._field("_feed")
            getter = getattr(feed, "image", None) if feed is not None else None
            if callable(getter):
                image = getter()
        if image is None:
            return None                     # no picture arrived: no FrameArrived for the shadow either
        holding = self.paused()
        pending = bool(self._field("_display_seek_pending", False))
        # THE comparison decides first: the page's one `may_paint(triple)` answer, which already owns the hold, the
        # pending seek and the ask's generation. The engine below applies the SAME facts as its own event; a page
        # that paints owns one (a page without a presenter raises `NoPresenter`), so there is no second-decision path.
        verdict = self._admit(FEED, self.shown_time(), self.picture_seek_answer(), holding, pending)
        if not verdict.paint:
            # The picture's own refusal (`held`/`seek`/`moment`) never reaches the sink's one counter, so name it
            # here with the transport facts that decided it. The gesture/empty-field/stranger codes still reach the
            # sink, whose `sink drop` line is the one that counts them.
            telemetry.decision_line("admission refused", (FEED, str(verdict.code)),
                                    source=FEED, why=str(verdict.code), reason=verdict.why or "-",
                                    held=int(holding), pending=int(pending),
                                    seek_answer=self.picture_seek_answer() or "-")
            # An OWNER refusal (the gesture, an empty field, a stranger) is the sink's to count and name: one
            # `sink drop why=...` line, even when the picture never reaches it. A PICTURE refusal (`held`/`seek`)
            # is the engine's silent no-op - the adopted refusal the shadow pins - so it is not counted here.
            if verdict.code in ("panning", "queue-empty", "source"):
                record = getattr(self._host, "_refuse_picture", None)
                if callable(record):
                    try:
                        record(FEED, verdict)
                    except Exception:
                        pass
            self._refused_stream = bool(pending and verdict.code == "seek")
            return False
        decide = getattr(self._host, "_decide_frame", None)
        if callable(decide) and decide(FEED, self.shown_time(), self.picture_seek_answer()) is False:
            telemetry.decision_line("admission refused", (FEED, "engine"),
                                    source=FEED, why="engine", pane_moment=self.shown_time() or "-",
                                    seek_answer=self.picture_seek_answer() or "-")
            # The engine refused a picture the page's comparison admitted. The engine is the adopter and there is no
            # "no presenter" answer left to fall back to (wave W3b): a refusal here is a real one.
            return False
        self.commit(FEED, self.shown_time(), image)
        if holding:
            # That was the requested frame (a held pane gets no other published ones): hold again from here, and let
            # the renderer stop staging for a picture nobody is following. The ask's ONE writer closes it (and tells
            # the engine) BEFORE `set_wanted`, whose owner read includes the pending ask.
            self._set("_display_loan_paid", True)
            seek_use_case.set_display_ask(self._host, pending=False, why="answer", holder=self._ask_holder())
            writer = getattr(self._host, "_write_display_wanted", None)
            if callable(writer):
                # The page's ONE byte writer (wave W4c2, B.6): the engine answers, and the page writes once.
                writer(False)
            else:
                self.set_wanted(False)
        return True

    def _admit(self, source, moment, seek_answer, holding: bool, pending: bool):
        """The one comparison: the page builds the snapshot, the bridge supplies only the transport's own facts.

        A hand-built harness host has no page method, so the snapshot is assembled from the bridge's own fields and the
        SAME `preview.decision.may_paint` answers - there is no second gate either way.
        """
        build = getattr(self._host, "_admit_picture", None)
        if callable(build):
            epoch = int(getattr(self._host, "_result_generation", 0) or 0)
            return build(decision.Picture(source=source, epoch=epoch, moment=moment, seek_answer=seek_answer))
        state = decision.PaneState(
            painter=source,
            permitted=True,
            queue_empty=False,
            panning=False,
            epoch=0,
            moment=None,
            half_frame=0.0,
            paused=bool(holding),
            seek_pending=bool(pending),
            seek_generation=self._field("_seek_generation"),
            names_seek=self.picture_names_its_seek(),
            pair_required=False,
        )
        return decision.may_paint(decision.Picture(source=source, epoch=0, moment=moment,
                                                   seek_answer=seek_answer), state)

    # -- the one-frame loan -------------------------------------------------------------------------

    def ask(self, fraction: float, *, hold: bool = True) -> bool:
        """The legacy frame-0 ask; fails closed because no renderer decodes a frame on demand any more.

        A seek now reads the frame the renderer WROTE from the output file (the live tail) and past the produced edge
        shows the unprocessed plate. The ask/loan fields stay on this object for pictures already in flight and for
        hand-built pages, but nothing new is written: a loan nobody can pay would leave the pane refusing its own
        stream. `_renew_start_loan` keeps calling the same seam through the page's delegator; it is answered False.
        """
        if not seek_use_case.ON_DEMAND_SEEK_AVAILABLE:
            return False
        sent = seek_use_case.request_display_seek(self._host, float(fraction), hold=bool(hold))
        if sent:
            self._set("_display_loan_fraction", float(fraction))
            self._set("_display_loan_at", self._clock())
            # The ask is announced by the ONE writer of the seek generation (`request_display_seek`), not here: two
            # announcements made a second event with a second generation (3f step 3).
        return sent

    def _shadow_loan_asked(self, fraction: float) -> None:
        """Announce the ask to the page's shadow; the page keeps the engine, the bridge keeps the fact."""
        announce = getattr(self._host, "_shadow_loan_asked", None)
        if callable(announce):
            announce(float(fraction))

    def start_loan(self, fraction) -> None:
        """Begin this job's question (called from the start hold): a previous job's intent must not survive."""
        seek_use_case.set_display_ask(self._host, pending=False, why="new-loan", holder=self._ask_holder())
        # The intent is recorded BEFORE the ask: the first write can fail outright (the reader is not attached yet
        # right after `Popen`), and a renewal keyed on "the ask went out" would then never run.
        self._set("_display_loan_fraction", None if fraction is None else float(fraction))
        self._set("_display_loan_at", 0.0)
        self._set("_display_loan_retried", False)
        self._set("_display_loan_paid", False)
        self._set("_display_loan_asks", 0)

    def reset_loan(self) -> None:
        """A job's one-frame loan cannot outlive its block: whoever owns the pane next asks its own question."""
        self._set("_display_loan_fraction", None)
        self._set("_display_loan_retried", False)
        self._set("_display_loan_paid", False)
        self._set("_display_loan_asks", 0)

    def clear_pending(self) -> None:
        """Drop a pending seek without touching the loan (a new job, or the end of one)."""
        seek_use_case.set_display_ask(self._host, pending=False, why="cleared", holder=self._ask_holder())

    def _renew_start_loan(self) -> None:
        """Ask again for the one frame a HELD pane stands on, while no picture answers the ask.

        The defect this closes, measured in the owner's own session (2026-12-02): the start holds the pane at 0 s and
        asks for frame 0, but the ask is written right after `Popen` - seconds before the backend exists as a process,
        let alone attaches the seek block. `SeekState.pending()` only acts on a generation NEWER than the one it saw
        at attach, so that first request is silently consumed as the baseline; `_display_seek_pending` then stays set
        for the whole render and the frame gate refuses every published picture, leaving the pane EMPTY. Asking again
        is the repair: the next write is a generation the attached renderer has not acted on yet.

        "Answered" is `_display_loan_paid` - a picture that NAMED this ask reached the pane - and nothing else. Only
        the LOAN is renewed, never a human press: a press owns its own decide/turnaround pair and its session's
        deadline to close it. The renewal WAITS for the renderer to produce (`currentFrame > 0`): before the first
        frame every write is its attach-time baseline, and a burst of asks would supersede its own answer.

        It keeps asking until the ask is paid (`producer-surface.md` §D, D3): a bounded three re-asks one second
        apart stopped before a render whose block attaches late could ever act on one, and the held pane stayed empty
        for the rest of the render (the recorded engine build alone is 62 s). The interval doubles and is capped
        instead (`START_LOAN_RETRY_MAX_S`), so the repair cannot become a poll that supersedes its own answer.
        """
        from .transport import telemetry     # local: the ask's write-site lines are pinned by REPORT.md
        if bool(self._field("_display_loan_paid", False)):
            telemetry.decision_line("loan guard", ("paid",), why="loan-already-paid", source="feed",
                                    asks=int(self._field("_display_loan_asks", 0) or 0))
            return
        fraction = self._field("_display_loan_fraction")
        if fraction is None:
            telemetry.decision_line("loan guard", ("no-fraction",), why="no-loan-fraction", source="feed")
            return
        if int(getattr(self._host, "currentFrame", 0) or 0) <= 0:
            telemetry.decision_line("loan guard", ("no-frames",), why="renderer-produced-nothing",
                                    source="feed", fraction=f"{float(fraction):.4f}")
            return                  # the renderer has produced nothing: a write now is its attach-time baseline
        asks = int(self._field("_display_loan_asks", 0) or 0)
        base = float(getattr(self._host, "START_LOAN_RETRY_S", self.START_LOAN_RETRY_S) or self.START_LOAN_RETRY_S)
        ceiling = float(self.START_LOAN_RETRY_MAX_S)
        # No cap on the NUMBER of asks - a loan outlives a slow attach, and the pane has nothing else to show. The
        # interval doubles instead, so the repair cannot become a one-second poll that supersedes its own answer.
        retry_s = min(base * (2.0 ** max(0, asks)), ceiling)
        if self._clock() - float(self._field("_display_loan_at", 0.0) or 0.0) < retry_s:
            telemetry.decision_line("loan guard", ("backoff", asks), why="retry-window", source="feed",
                                    asks=asks, retry_s=f"{retry_s:.2f}")
            return
        ticket = getattr(self._host, "_press", None)
        if ticket is not None and getattr(ticket, "open", False):
            telemetry.decision_line("loan guard", ("press-open",), why="press-owns-its-ask", source="feed",
                                    press=getattr(ticket, "id", "-"))
            return                  # a press owns its ask; the loan does not double it
        if getattr(self._host, "_seek_pressed_at", None) is not None:
            telemetry.decision_line("loan guard", ("press-in-flight",), why="strip-press-in-flight", source="feed")
            return                  # a strip press is in flight: its own route and settle line own the answer
        if not seek_use_case.request_display_seek(self._host, float(fraction), hold=True):
            telemetry.decision_line("loan guard", ("no-answer",), why="no-process-block-or-length",
                                    source="feed", fraction=f"{float(fraction):.4f}")
            return                  # no process, no block, no clip length: nothing would answer
        self._set("_display_loan_at", self._clock())
        # A re-ask writes a NEW generation, superseding the answer to the previous one: `request_display_seek` (the one
        # writer) announced it, so the engine's ask already follows it (3f step 3).
        self._set("_display_loan_asks", int(self._field("_display_loan_asks", 0) or 0) + 1)
        if not self._field("_display_loan_retried", False):
            self._set("_display_loan_retried", True)
            log("preview: the one-frame loan has not been answered yet (the renderer attaches after its engine "
                "load); asking again until it paints")
