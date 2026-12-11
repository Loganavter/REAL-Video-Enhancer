"""A live theme switch re-colours the Logs pane's already-buffered lines.

Offscreen only - this cell cannot boot the app, so the pane is driven through the shipped append path
(`ProcessTab.syncRenderConsole`) into a real toolkit `ConsoleView`. Three real `LogLine`s are buffered, the palette is
flipped with the same `ThemeManager.set_theme` signal the app uses, and both sides of a dark -> light -> dark switch
are read back and compared against the tokens resolved at that moment - never a literal hex. The live window walk is
left to the supervisor (`LIVE-PROOF WANTED:` in DONE.md).

Scope note: the Home wordmark is NOT themed by this change and is not asserted here. `icons/logo-v2.svg` is
multi-colour artwork (purple gradient, white circle, dark play triangle), so resolving it through a `SourceIn` tint
flattens it (rank 4 of `_reference/THEME_SWITCH_REPORT.md` is REFUTED - supervisor evidence: the themed pixmap is one
colour in dark and a solid dark blob in light, while the shipped pixmap renders the artwork correctly on both).
"""

from __future__ import annotations

import os
import sys
import types

import pytest

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

# The tab module imports two optional desktop integrations; neither is needed to resolve console colours. Same stubs
# the tab-level tests use, so the shipped method under test is still the one that runs.
for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module


def _toolkit(qapp) -> None:
    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    UiScale.get_instance().set_factor(1.0)
    i18n.configure_i18n("en")
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)


def _build_tab(console):
    """A `ProcessTab` carrying only what `syncRenderConsole` touches, with three buffered lines.

    One line per paint slot that differs between themes: phase (accent token), error (red token), warn (the view's
    default token) - plus a status line, which is the italic ambient row.
    """
    from src.ui.tabs import ProcessTab as process_tab_module
    from src.ui.render.render_log import LEVEL_ERROR, LEVEL_PHASE, LEVEL_STATUS, LEVEL_WARN, LogLine

    tab = object.__new__(process_tab_module.ProcessTab)
    tab.page_handles = types.SimpleNamespace(logs=types.SimpleNamespace(renderOutput=console))
    tab.renderLogLines = [
        LogLine("BACKEND: Rendering", LEVEL_PHASE),
        LogLine("error: device out of memory", LEVEL_ERROR),
        LogLine("warn: falling back", LEVEL_WARN),
        LogLine("Preparing frame 1/500", LEVEL_STATUS),
    ]
    tab.syncRenderConsole()
    return tab


def _colours(lines):
    return [line.color.name() if line.color is not None else None for line in lines]


def test_buffered_console_lines_follow_a_live_theme_switch(qapp):
    from PySide6.QtGui import QColor

    from sli_ui_toolkit.theme import ThemeManager
    from sli_ui_toolkit.ui.widgets.composite.console_view import ConsoleView

    from src.ui.tabs import ProcessTab as process_tab_module

    _toolkit(qapp)
    manager = ThemeManager.get_instance()
    previous_theme = manager.get_current_theme()

    console = None
    try:
        console = ConsoleView()
        console.set_max_lines(4000)
        tab = _build_tab(console)
        assert len(console.lines()) == len(tab.renderLogLines)

        # The relay is a QObject PARENTED to the console, which is what gives a plain (non-QObject) page owner Qt's
        # automatic disconnect when the pane dies - a later switch must not paint a deleted widget.
        relay = tab._console_theme_relay  # noqa: SLF001 - the wiring under test
        assert relay is not None and relay.parent() is console

        original = list(console.lines())

        def snapshot():
            qapp.processEvents()
            # What the same ingest resolves RIGHT NOW, from the live palette - not a hard-coded colour.
            fresh = process_tab_module.ProcessTab._console_lines(tab.renderLogLines)
            return {
                "lines": list(console.lines()),
                "fresh": _colours(fresh),
                "default_ink": QColor(console._text_color).name(),  # noqa: SLF001 - the view's refreshed default
                "expected_default": QColor(manager.get_color("dialog.text")).name(),
            }

        manager.set_theme("dark", qapp, await_ripples=False)
        dark = snapshot()
        manager.set_theme("light", qapp, await_ripples=False)
        light = snapshot()
        manager.set_theme("dark", qapp, await_ripples=False)
        again = snapshot()
    finally:
        manager.set_theme(previous_theme, qapp, await_ripples=False)
        if console is not None:
            console.close()
            console.deleteLater()
        qapp.processEvents()

    # Content is untouched by a switch; every coloured line carries the palette resolved at switch time, and the
    # default-ink rows follow the view's own refreshed default token.
    for name, snap in (("dark", dark), ("light", light), ("dark-again", again)):
        assert len(snap["lines"]) == len(original), f"{name}: the switch changed the number of log lines"
        for before, after, expected in zip(original, snap["lines"], snap["fresh"]):
            assert (after.text, after.bold, after.italic) == (before.text, before.bold, before.italic), (
                f"{name}: the switch changed log content")
            actual = after.color.name() if after.color is not None else None
            assert actual == expected, f"{name}: '{after.text}' kept {actual} instead of the palette's {expected}"
        assert snap["default_ink"] == snap["expected_default"], f"{name}: the view's default ink went stale"

    assert _colours(dark["lines"]) != _colours(light["lines"]), (
        "the buffered lines kept their original theme's colours")
    assert _colours(again["lines"]) == _colours(dark["lines"]), (
        "switching back did not restore the original colours")
    assert light["default_ink"] != dark["default_ink"], "the default-ink line did not follow the view's palette"

    # The accent and error tokens are theme-dependent in this pair of themes; if they ever collapse to one value the
    # assertions above would go quiet, so pin that the ingest itself moved.
    assert [c for c in _colours(dark["lines"]) if c is not None] != [
        c for c in _colours(light["lines"]) if c is not None]


def test_the_console_relay_dies_with_its_console(qapp):
    """A switch after the pane is gone must be a no-op, not a call into a deleted widget."""
    import shiboken6

    from sli_ui_toolkit.theme import ThemeManager
    from sli_ui_toolkit.ui.widgets.composite.console_view import ConsoleView

    _toolkit(qapp)
    manager = ThemeManager.get_instance()
    previous_theme = manager.get_current_theme()

    try:
        console = ConsoleView()
        tab = _build_tab(console)
        relay = tab._console_theme_relay  # noqa: SLF001 - the wiring under test

        shiboken6.delete(console)
        assert not shiboken6.isValid(relay), "the relay outlived the console it repaints"

        other = "light" if previous_theme != "light" else "dark"
        manager.set_theme(other, qapp, await_ripples=False)  # must not raise
        manager.set_theme(previous_theme, qapp, await_ripples=False)
        qapp.processEvents()

        # A rebuilt pane must get its own relay: the dead one is not reused.
        rebuilt = ConsoleView()
        try:
            rebuilt_tab = _build_tab(rebuilt)
            assert rebuilt_tab._console_theme_relay is not relay  # noqa: SLF001
            assert rebuilt_tab._console_theme_relay.parent() is rebuilt  # noqa: SLF001
        finally:
            rebuilt.close()
            rebuilt.deleteLater()
            qapp.processEvents()
    finally:
        manager.set_theme(previous_theme, qapp, await_ripples=False)
        qapp.processEvents()
