"""The presenter's ONE state, and the transport's ONE writer (phase 5b-6).

Why this module exists. The controller split moved the queue, the display block, the two file followers, the render job
and the compare out of `ProcessTab`, and each of them kept reading a handful of facts the page still owned in its own
fields: whether the transport holds a frame, which presenter last painted (`_sink`), the shadow engine that watches the
same decisions, and the one owner snapshot. Every reader was another place the answer could be spelled differently -
`getattr(page, "_preview_paused", True)` with a default of True here and False there, a `_sink` read that was None on a
fresh page and a presenter after the first picture. That is the defect class `harness/docs/CODE_PATTERNS.md` §2 names:
one fact, one owner, one writer, and a test that fails when a second appears.

`PreviewHost` is that owner, and it is a collaborator object (CODE_PATTERNS §1 "who owns the state") because the state
has its own lifecycle: the hold is written by the bars, the job's start and the tab switch; the sink is built lazily on
the first picture; the shadow engine is replaced at every job start. The page keeps the widgets, the wiring and the
delegators that carry the old names (`ProcessTab._preview_paused`, `_sink`, `_shadow`, `_preview_sink`, `_shadow_observe`).

What lives here, and nothing else:

* **the hold** - `_preview_paused`, written by `set_paused` (the transport's entry: the flag, the owner-specific effects,
  then the shadow's event) and by `set_held` (the state-only write the job start uses, which must not run those effects
  from a worker thread). `paused()` is the only read the bridges and the compare get;
* **the presenter** - `sink()`, built once from the page's callables (`build_sink`), because the sink is the only thing
  that writes "what is on the pane" and a second construction site would be a second writer;
* **the shadow** - `shadow()` / `set_shadow()`, and `observe(event)`, the one place an event reaches the engine. The
  engine watches and never performs (see `preview/shadow.py`);
* **the owner snapshot** - `owner()`, the one frozen read of the page's inputs (`inputs_of`) answered by the pure policy
  (`owner_of`). It is NOT cached: a one-frame loan lives for one paint, and a cached owner would go stale exactly there.

There is no Qt widget in here and no import of `ProcessTab`: the page is injected in `__init__` and read through the
attributes its accessors already published (`_active_picture_source`, `_commit_result`, `_decode_poster_frame`,
`_result_generation`, `_shadow_view`, the queue fields `inputs_of` reads). The class is a `QObject` so a caller on a
worker thread can use it as the context object of `QTimer.singleShot` when it needs the GUI thread.
"""

from __future__ import annotations

from PySide6.QtCore import QObject

from .engine import PauseToggled, SetWanted, Wanted
from .inputs import inputs_of
from .decision import WriteRegistry
from .owner import owner_of
from .port import PreviewHostPort
from .shadow import MismatchView, ShadowEngine
from .sink import PreviewSink
from .use_cases import transport

__all__ = ["NoPresenter", "PreviewHost", "build_sink", "hold"]


class NoPresenter(RuntimeError):
    """A page that paints was asked to decide a picture without owning an engine (wave W3b).

    The old answer was `None` = "this page has no presenter, keep the older gates". A hand-built harness page took
    that branch silently, so a double that never built a presenter read exactly like a migrated one. There is no
    second decision now: a page that paints installs one (`tests/preview/page_presenter.py` primes a double).
    """


#: "Build a fresh engine" for `PreviewHost(shadow=...)`. An explicit `None` means "no engine at all": since wave W3b a
#: page that paints cannot take that state (`decide` raises `NoPresenter`), but a diagnostic-only page may still carry
#: no shadow, so the sentinel remains the difference between "not given" and "deliberately none".
_FRESH_ENGINE = object()


def hold(page, paused: bool = True) -> None:
    """Write one page's transport hold as STATE ONLY - the job start/end write, never the transport's effects.

    Lives here because the hold is this module's fact. The shipped page writes through `PreviewHost.set_held` (the one
    writer); a hand-built harness page (`job.py` is driven with a `SimpleNamespace` carrying the page's fields) keeps
    its own field, exactly as `render_job._set_host` writes one. `setattr` is the write, so the writer stays singular.
    """
    setter = PreviewHostPort(page).ensure_host()
    if setter is not None:
        setter().set_held(bool(paused))
        return
    setattr(page, "_preview_paused", bool(paused))


def build_sink(page) -> PreviewSink:
    """The pane's ONE presenter (`preview.sink`), wired to the page it presents for.

    Module-level so the page and the host cannot drift into two wiring lists: the sink asks the owner table once per
    picture (`active_source`), the page's epoch (`current_serial`), and commits through the page's one result route.
    """
    port = PreviewHostPort(page)
    return PreviewSink(
        active_source=page._active_picture_source,
        # The sink compares each picture's passport against the page's epoch through this callable: it never imports
        # the page, and there is no second generation counter to keep in step.
        current_serial=port.generation,
        # THE comparison: the page builds the pane's one snapshot and asks `preview.decision.may_paint`. The sink does
        # not re-AND the answer, so a picture one site admitted cannot be refused by the next for a different rule.
        decide=page._admit_picture,
        commit=page._commit_result,
        poster_commit=lambda image, generation: page._commit_result(0.0, image, generation),
        poster_provider=page._decode_poster_frame,
    )


class PreviewHost(QObject):
    """The presenter's state for one page: the hold, the sink, the shadow and the owner snapshot."""

    def __init__(self, page, parent: QObject | None = None, *, paused: bool = True, sink=None,
                 shadow=_FRESH_ENGINE) -> None:
        super().__init__(parent)
        #: The page the facts are read from and the effects run on. Duck-typed on purpose: the harness builds pages
        #: with `object.__new__(ProcessTab)` and the page's own fields, and those must keep working.
        self._page = page
        #: The runtime single-writer answer (wave W5c): `set_held` records itself beside the store.
        self._write_registry = WriteRegistry()
        #: THE transport hold (`_preview_paused`): True = the pane stands on its frame. One writer, `set_held`.
        self.set_held(bool(paused))
        #: The pane's presenter, created on the first picture (`sink()`); `None` until then, because a page that has
        #: painted nothing has no source to name and every reader must see exactly that.
        self._sink = sink
        #: The engine in SHADOW (plan P3b): it has its own state and its own effects, and NOTHING it computes is
        #: performed. A job start replaces it (`set_shadow`), so one job's epoch cannot leak into the next one's log.
        self._shadow = ShadowEngine() if shadow is _FRESH_ENGINE else shadow

    # -- the runtime write registry ------------------------------------------------------------------

    @property
    def write_registry(self):
        """The one registry this host records its writes into, created on first use.

        A hand-built host (`PreviewHost.__new__(PreviewHost)` plus its fields, the harness pattern the suite uses in
        dozens of places) never runs `__init__`, so the registry has to exist lazily: `set_held` is the first writer and
        it must not turn a documented harness shape into an AttributeError (measured 2026-12-12 on the W5c branch).
        """
        registry = self.__dict__.get("_write_registry")
        if registry is None:
            registry = WriteRegistry()
            self.__dict__["_write_registry"] = registry
        return registry

    # -- the hold ------------------------------------------------------------------------------------

    def paused(self) -> bool:
        """Whether the transport holds a frame - the one read the bridges and the compare get."""
        return bool(self._preview_paused)

    def set_held(self, paused: bool) -> None:
        """Write the hold and NOTHING else: the job start's path, which runs on a worker thread.

        `set_paused` is the transport's entry and this is its state half. Kept separate because the start's hold must
        not run the owner-specific effects (stopping a playback tail, resuming a decoder, clearing the request byte)
        from the render worker: those are widget-adjacent policy that belongs on the GUI thread, and the start applies
        its own state before the worker exists (`render_job._hold_pane_at_the_start`).
        """
        self._preview_paused = bool(paused)
        self.write_registry.record("_preview_paused", "set_held")

    def set_paused(self, paused: bool) -> None:
        """THE transport entry: write the hold, apply it to whichever owner paints, then observe the change.

        The effects live in `use_cases/transport.on_preview_pause_toggled` (one state for both owners of the pane: the
        live tail stops polling, the finished-file decoder pauses, the queue item plays or holds, and a held picture
        clears the renderer's request byte). This object owns the FLAG; that function owns what the flag does.
        """
        paused = bool(paused)
        self.set_held(paused)
        transport.on_preview_pause_toggled(self._page, paused)
        self.observe(PauseToggled(paused=paused))

    def toggle_paused(self) -> None:
        """Flip the hold exactly once - the bar's PLAY_PAUSE, expressed as the state it lands on."""
        self.set_paused(not self._preview_paused)

    # -- the presenter, the shadow, the owner ---------------------------------------------------------

    def sink(self) -> PreviewSink:
        """The pane's ONE presenter, built on first use (`build_sink`)."""
        if self._sink is None:
            self._sink = build_sink(self._page)
        return self._sink

    def present_sink(self):
        """The presenter if one exists, `None` on a page that has painted nothing yet (never builds one)."""
        return self._sink

    def set_sink(self, sink) -> None:
        """Adopt a presenter - the harness' hand-wired sink, and nothing in the shipped wiring."""
        self._sink = sink

    def sink_source(self):
        """The producer of the picture the sink last committed, or None when no presenter has run yet."""
        sink = self._sink
        source = getattr(sink, "current_source", None)
        if not callable(source):
            return None
        try:
            return source()
        except Exception:
            return None

    def shadow(self):
        """The engine watching this page, or `None` when it deliberately carries none (it then cannot decide)."""
        return self._shadow

    def set_shadow(self, engine) -> None:
        """Replace the engine: a fresh one per job; `None` leaves a page that cannot decide a frame (`NoPresenter`)."""
        self._shadow = engine

    def not_ready(self):
        """The ENGINE's plate answer (rule 10) for the facts the page last reported, `None` with no engine."""
        shadow = self._shadow
        if shadow is None:
            return None
        try:
            return bool(shadow.state.not_ready())
        except Exception:
            return None

    def phase(self):
        """The ENGINE's phase for the facts the page last reported, or `None` when this page carries no engine.

        A phase is a READING of `EngineState`, not a stored field: the page hands the engine its numbers (one
        `Progressed`) and passes this answer to the controller, so the page-side derivation is only the no-engine and
        command-between-pushes fallback (wave W4c1).
        """
        shadow = self._shadow
        if shadow is None:
            return None
        try:
            return shadow.state.phase()
        except Exception:
            return None

    def owner(self):
        """The one owner snapshot: read the page's inputs once, answer the pure policy."""
        return owner_of(inputs_of(self._page))

    def decide(self, event) -> bool:
        """ADOPTED (3f step 2): the engine's answer to "may this event happen" - `True` or `False`.

        A page with no engine does not get a third answer: `NoPresenter` says so out loud (wave W3b), because `None`
        used to mean "the page keeps its older gates" and a harness double took it silently. An engine that RAISES is
        a bug, not a policy: the conservative answer is a refusal, never the page's fallback, and never a paint the
        engine did not decide. The event is applied ONCE here, so an adopting caller must not also `observe` it.
        """
        shadow = self._shadow
        if shadow is None:
            raise NoPresenter("this page has no engine: a page that paints must own its presenter")
        try:
            return bool(shadow.decide(event))
        except Exception:
            return False

    def observe(self, event, view=None) -> None:
        """Hand one event and the page's verdict to the shadow; its effects are discarded, never performed."""
        shadow = self._shadow
        if shadow is None:
            return
        if view is None:
            reader = getattr(self._page, "_shadow_view", None)
            view = reader() if callable(reader) else None
        try:
            shadow.observe(event, page=view)
        except Exception:
            pass                      # a diagnostic beside the page must never change the page

    def wanted(self, page_wants: bool) -> bool:
        """The ONE performed effect (wave W4c2, B.6): the page announces the byte it wants, the engine answers.

        Every other effect on these events is observed and discarded (the shadow's rule). The request byte is the
        first one ADOPTED, because it has no second writer: the renderer stages a picture only while it is set, the
        page wrote it from four places, and a page that has just emptied its pane has nowhere else to take it back
        from. The engine is asked with `Wanted` and its `SetWanted` answer is what the caller writes - once, through
        `ProcessTab._write_display_wanted`. A page with no engine keeps its own answer (the harness contract).
        """
        shadow = self._shadow
        if shadow is None:
            return bool(page_wants)
        try:
            effects = shadow.observe(Wanted(bool(page_wants)), page=MismatchView())
        except Exception:
            return bool(page_wants)
        for effect in effects:
            if isinstance(effect, SetWanted):
                return bool(effect.wanted)
        try:
            return bool(shadow.state.wanted)
        except Exception:
            return bool(page_wants)
