"""A live theme switch reaches the Home wordmark and the Logs pane's buffered lines.

Offscreen only - this cell cannot boot the app, so the two elements the owner sees are driven through the shipped
page and the real toolkit console: `HomePagePage.build()` produces the wordmark label, and the page's own
`syncRenderConsole` buffers three real `LogLine`s into a real `ConsoleView`. The palette is flipped with the same
`ThemeManager.set_theme` signal the app uses; both sides of a dark -> light -> dark switch are read back and compared,
never asserted as a literal hex. The live window walk is left to the supervisor (`LIVE-PROOF WANTED:` in DONE.md).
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

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _toolkit(qapp) -> None:
    from src.ui import i18n, toolkit_boot, toolkit_theme
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    UiScale.get_instance().set_factor(1.0)
    i18n.configure_i18n("en")
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)


def _channel(value: int) -> float:
    c = value / 255.0
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def _luminance(colour) -> float:
    return (0.2126 * _channel(colour.red()) + 0.7152 * _channel(colour.green())
            + 0.0722 * _channel(colour.blue()))


def _contrast(a, b) -> float:
    la, lb = _luminance(a), _luminance(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def _strongest_ink(image):
    """The most opaque pixel the glyph painted - with a SourceIn tint that pixel IS the resolved ink."""
    best = None
    for y in range(image.height()):
        for x in range(image.width()):
            colour = image.pixelColor(x, y)
            if colour.alpha() > 0 and (best is None or colour.alpha() > best.alpha()):
                best = colour
    assert best is not None, "the resolved wordmark painted no pixels"
    return best


def test_wordmark_and_buffered_console_lines_follow_a_live_theme_switch(qapp):
    from PySide6.QtCore import QSize
    from PySide6.QtGui import QColor

    from sli_ui_toolkit.theme import ThemeManager
    from sli_ui_toolkit.ui.widgets.composite.console_view import ConsoleView

    from src.ui import ProcessTab as process_tab_module
    from src.ui.pages.home_page import WORDMARK_NATIVE_PX, HomePagePage
    from src.ui.render_log import LEVEL_ERROR, LEVEL_PHASE, LEVEL_WARN, LogLine

    _toolkit(qapp)
    manager = ThemeManager.get_instance()
    previous_theme = manager.get_current_theme()

    root = None
    try:
        # The page under test: the SAME build the app calls, with a real file source because the suite stubs the
        # compiled qrc (the shipped `:/icons/icons/logo-v2.svg` cannot resolve without it).
        page = HomePagePage()
        root = page.build()
        root.resize(900, 700)
        root.show()
        logo = os.path.join(_ROOT, "icons", "logo-v2.svg")
        assert os.path.isfile(logo), logo
        page.label_2.set_source(logo)
        assert callable(getattr(page.label_2, "resolved_icon", None)), "the wordmark is still a raw QPixmap label"

        # Three buffered lines, each with a different paint slot: phase (accent token), error (red token), warn
        # (the view's default token). `syncRenderConsole` is the shipped append path; the theme relay is installed
        # there, so this is the same wiring a real render tick establishes.
        console = ConsoleView()
        console.set_max_lines(4000)
        tab = object.__new__(process_tab_module.ProcessTab)
        tab.page_handles = types.SimpleNamespace(logs=types.SimpleNamespace(renderOutput=console))
        tab.renderLogLines = [
            LogLine("BACKEND: Rendering", LEVEL_PHASE),
            LogLine("error: device out of memory", LEVEL_ERROR),
            LogLine("warn: falling back", LEVEL_WARN),
        ]
        tab.syncRenderConsole()
        assert len(console.lines()) >= 3
        original = list(console.lines())

        def snapshot():
            qapp.processEvents()
            icon = page.label_2.resolved_icon()
            assert not icon.isNull(), "the wordmark handle resolved to no icon"
            image = icon.pixmap(QSize(WORDMARK_NATIVE_PX, WORDMARK_NATIVE_PX)).toImage()
            ink = _strongest_ink(image)
            # What the same ingest would resolve RIGHT NOW, from the live palette - not a hard-coded colour.
            fresh = process_tab_module.ProcessTab._console_lines(tab.renderLogLines)
            return {
                "ink": ink.name(),
                "expected_ink": QColor(manager.get_color("dialog.text")).name(),
                "pixmap": page.label_2.pixmap(),
                "contrast": _contrast(ink, QColor(manager.get_color("surface.page"))),
                "lines": list(console.lines()),
                "fresh": [line.color.name() if line.color is not None else None for line in fresh],
                "default_ink": QColor(console._text_color).name(),  # noqa: SLF001 - the view's own refreshed default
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
        if root is not None:
            root.close()
            root.deleteLater()
        qapp.processEvents()

    # Wordmark: non-null on every theme, its ink IS the palette's text token, and it contrasts with the page plate.
    for name, snap in (("dark", dark), ("light", light), ("dark-again", again)):
        assert not snap["pixmap"].isNull(), f"{name}: the label has no pixmap to paint"
        assert snap["ink"] == snap["expected_ink"], (
            f"{name}: wordmark ink {snap['ink']} is not the palette's {snap['expected_ink']}")
        assert snap["contrast"] >= 4.5, f"{name}: wordmark does not contrast its page ({snap['contrast']:.2f}:1)"
    assert dark["ink"] != light["ink"], "the wordmark kept one ink across the switch"
    assert again["ink"] == dark["ink"], "switching back did not restore the dark ink"

    # Console: text and emphasis are untouched; every coloured line carries the palette resolved at switch time,
    # and the default-ink line (None) follows the view's refreshed default token.
    for name, snap in (("dark", dark), ("light", light), ("dark-again", again)):
        assert len(snap["lines"]) == len(original), f"{name}: the switch changed the number of log lines"
        for before, after, expected in zip(original, snap["lines"], snap["fresh"]):
            assert (after.text, after.bold, after.italic) == (before.text, before.bold, before.italic), (
                f"{name}: the switch changed log content")
            actual = after.color.name() if after.color is not None else None
            assert actual == expected, f"{name}: '{after.text}' kept {actual} instead of the palette's {expected}"
        assert snap["default_ink"] == snap["expected_default"], f"{name}: the view's default ink went stale"
    assert [line.color.name() if line.color is not None else None for line in dark["lines"]] != [
        line.color.name() if line.color is not None else None for line in light["lines"]], (
        "the buffered lines kept their original theme's colours")
    assert [line.color.name() if line.color is not None else None for line in again["lines"]] == [
        line.color.name() if line.color is not None else None for line in dark["lines"]], (
        "switching back did not restore the original colours")
    assert light["default_ink"] != dark["default_ink"], "the default-ink line did not follow the view's palette"
