"""RVE's own inspector families: the widgets the toolkit cannot describe by itself.

Why this exists (owner, 2026-12-04: "в blinktable эта штука работала идеально"). BlinkTable's Inspector reads each
widget's DECLARATION - an `InspectSpec` on the widget, or a family in the toolkit's registry - and falls back to a
generic dump otherwise. RVE declares nothing, so `inspect_widget()` answered `fields=0 regions=0` for every control and
the keyboard map had to be guessed from geometry instead of read from the widgets.

These families are the declaration RVE owns: the process page's deck and its open stage, the queue table, and the
preview's band. They are registered with a positive priority, so they win over a toolkit generic with the same matcher.

The values are READ, never invented: each row is a getter that exists on the widget today. A getter that raises is left
out of the inspection instead of breaking it (the toolkit's `from_getters` contract).
"""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import QWidget

from sli_ui_toolkit.ui.inspector.contract import FieldKind, InspectField, WidgetInspection
from sli_ui_toolkit.ui.inspector.extract import from_getters, from_qt_props
from sli_ui_toolkit.ui.inspector.registry import register_family

_INSTALLED = False


def _deck_rows(deck) -> list[str]:
    """The deck's walkable rows RIGHT NOW - the same declaration the navigation reads (`TileDeck.nav_rows`)."""
    provider = getattr(deck, "nav_rows", None)
    if not callable(provider):
        return []
    return [type(row).__name__ + (":" + row.objectName() if row.objectName() else "") for row in provider()]


def _deck_island(deck) -> bool:
    """Is a stage open? The open stage is the deck's own surface (`TileDeck.nav_rows` answers the panel then)."""
    return getattr(deck, "_open", None) is not None


def _deck_stage_controls(deck) -> int:
    """How many focusable controls the open stage exposes - what a keyboard map has to cover."""
    open_id = getattr(deck, "_open", None)
    if open_id is None:
        return 0
    tile = deck.tile(open_id) if callable(getattr(deck, "tile", None)) else None
    panel = tile.panel() if tile is not None else None
    if panel is None:
        return 0
    from sli_ui_toolkit.ui.managers.nav_rows import accepts_keyboard_focus

    return sum(1 for child in panel.findChildren(QWidget) if accepts_keyboard_focus(child) and child.isVisible())


def _queue_rows(table) -> int:
    rows = getattr(table, "rows", None)
    return len(rows()) if callable(rows) else -1


def _queue_current(table) -> int:
    getter = getattr(table, "current_row", None)
    return getter() if callable(getter) else -1


def _install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return

    def _deck_matches(widget: QWidget) -> bool:
        return type(widget).__name__ == "TileDeck"

    def _deck_extract(widget: QWidget, theme_manager: Any = None) -> WidgetInspection:
        state = from_getters(widget, (
            ("open_stage", lambda w: getattr(w, "_open", None)),
            ("island_open", _deck_island),
            ("stage_controls", _deck_stage_controls),
            ("rows", _deck_rows),
        ))
        return WidgetInspection(family="rve.deck", state=state, docs="src/ui/devtools/inspector_families.py")

    def _queue_matches(widget: QWidget) -> bool:
        return type(widget).__name__ == "RenderQueueTable"

    def _queue_extract(widget: QWidget, theme_manager: Any = None) -> WidgetInspection:
        state = from_getters(widget, (
            ("rows", _queue_rows),
            ("current_row", _queue_current),
        )) + from_qt_props(widget)
        return WidgetInspection(family="rve.queue_table", state=state,
                                docs="src/ui/devtools/inspector_families.py")

    def _preview_matches(widget: QWidget) -> bool:
        return type(widget).__name__ == "PreviewControls"

    def _preview_extract(widget: QWidget, theme_manager: Any = None) -> WidgetInspection:
        state = from_getters(widget, (
            ("buttons", lambda w: [b.objectName() or type(b).__name__ for b in w.focus_chain()]),
            ("focusable_count", lambda w: len(w.focus_chain())),
        )) + from_qt_props(widget)
        return WidgetInspection(family="rve.preview_band", state=state,
                                docs="src/ui/preview/controls.py")

    _RAIL_NAMES = ("homeBtn", "processBtn", "settingsBtn", "downloadBtn")

    def _rail_matches(widget: QWidget) -> bool:
        return widget.objectName() in _RAIL_NAMES

    def _rail_extract(widget: QWidget, theme_manager: Any = None) -> WidgetInspection:
        state = from_getters(widget, (
            ("page", lambda w: w.objectName().removesuffix("Btn")),
            ("checked", lambda w: bool(w.isChecked()) if callable(getattr(w, "isChecked", None)) else None),
            ("focus_policy", lambda w: int(w.focusPolicy())),
        )) + from_qt_props(widget)
        return WidgetInspection(family="rve.rail_button", state=state,
                                docs="src/ui/shell/window.py")

    def _field_matches(widget: QWidget) -> bool:
        return type(widget).__name__ in ("CustomLineEdit", "ConsoleView")

    def _field_extract(widget: QWidget, theme_manager: Any = None) -> WidgetInspection:
        state = from_getters(widget, (
            ("text", lambda w: (w.text() if callable(getattr(w, "text", None)) else "")[:80]),
            ("read_only", lambda w: bool(getattr(w, "isReadOnly", lambda: False)())),
            ("focus_policy", lambda w: int(w.focusPolicy())),
        )) + from_qt_props(widget)
        return WidgetInspection(family="rve.field", state=state, docs="src/ui/pages/handles.py")

    register_family("rve.deck", _deck_matches, _deck_extract, priority=20)
    register_family("rve.queue_table", _queue_matches, _queue_extract, priority=20)
    register_family("rve.preview_band", _preview_matches, _preview_extract, priority=20)
    register_family("rve.rail_button", _rail_matches, _rail_extract, priority=25)
    register_family("rve.field", _field_matches, _field_extract, priority=20)
    _INSTALLED = True


def ensure() -> None:
    """Register the families once (idempotent)."""
    _install()
