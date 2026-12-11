"""Give a hand-built page the real presenter a painting page must own (wave W3b).

`_decide_frame` used to answer `None` for a page with no `ShadowEngine` and the frame routes then kept the page's
OLDER gates. A harness double that never built a presenter took that branch silently; wave W3b deleted it, so a
double must now carry the shipped engine - the same `engine.step` the live page runs - or `_decide_frame` raises
`NoPresenter`.

A fresh `ShadowEngine` starts on `NONE`, unheld, with serial 0 and no ask, so an unprimed double would refuse every
frame. `install_presenter` therefore announces the page's CURRENT facts as the events they already are: the owner
table's painter, the page's epoch, and the transport hold. The double reads as a page RESUMED mid-session, and every
later action (a press, a tab hand-over, a mint) reaches the engine through the shipped methods the test calls.
"""

from __future__ import annotations

from src.preview.engine import OwnerNamed, PauseToggled, SerialMinted
from src.preview.inputs import inputs_of
from src.preview.shadow import MismatchView, ShadowEngine, source_of
from src.ui.tabs.ProcessTab import _owner_table_source

__all__ = ["install_presenter", "prime_presenter"]


def prime_presenter(tab, engine: ShadowEngine | None = None) -> ShadowEngine:
    """Announce the page's painter, epoch and hold to `engine` (default: the one on the page).

    `MismatchView()` reports nothing: these are facts the page states, not verdicts to compare, so priming writes no
    line and the shadow's own tests still start from silence.
    """
    engine = engine if engine is not None else getattr(tab, "_shadow", None)
    if engine is None:
        raise AssertionError("a page that paints must own a ShadowEngine; install_presenter builds one")
    inputs = inputs_of(tab)
    engine.observe(OwnerNamed(source=source_of(_owner_table_source(tab, inputs)),
                              queue_empty=not inputs.queue_has_item), page=MismatchView())
    engine.observe(SerialMinted(serial=int(getattr(tab, "_result_generation", 0) or 0)), page=MismatchView())
    engine.observe(PauseToggled(paused=bool(getattr(tab, "_preview_paused", True))), page=MismatchView())
    return engine


def install_presenter(tab, *, rows: list | None = None) -> ShadowEngine:
    """Build the real engine on `tab` and prime it from the page's own state; return it."""
    engine = ShadowEngine(None if rows is None else rows.append)
    tab._shadow = engine
    return prime_presenter(tab, engine)
