"""Shared helpers consolidated from duplicated test-module definitions.

Each body is moved once from the per-file copies it replaces (same executable
AST; only the function name is public here and consumers import it under their
original local alias). Only standard-library and pytest imports live at module
scope, so importing this module never imports Qt before a test's
``pytest.importorskip("PySide6")``.
"""
from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import pytest


def settle_rounds_8(qapp, rounds: int = 8) -> None:
    for _ in range(rounds):
        qapp.processEvents()


def settle_turns_10(qapp, turns: int = 10) -> None:
    for _ in range(turns):
        qapp.processEvents()


def install_toolkit(qapp) -> None:
    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from sli_ui_toolkit.managers import UiScale

    UiScale.get_instance().set_factor(1.0)
    i18n.configure_i18n("en")
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)


def settle_turns_8(qapp, turns: int = 8) -> None:
    for _ in range(turns):
        qapp.processEvents()


def find_layer(layers, key: str):
    for entry in layers:
        if entry[0] == key:
            return entry
    return None


def settle_rounds_12(qapp, rounds: int = 12) -> None:
    for _ in range(rounds):
        qapp.processEvents()


def settle_rounds_10(qapp, rounds: int = 10) -> None:
    for _ in range(rounds):
        qapp.processEvents()


def row_edge_run(row):
    """The row's bottom edge as painted, from inside the rounded corners - ONE colour when the cell is one plate.

    Read off `grab()`, which renders the toolkit's pipeline on the offscreen platform (the QRhi preview is the thing that goes black, not this). `y = height - 2` is below the thumbnail (36 px tall, centred), the badge (18 px) and every text baseline, so the only thing that can paint there is a row-wide background. Per-region plates leave the column GAPS at their natural colour, which splits this run.
    """
    from src.ui.widgets.queue_table import QUEUE_ROW_RADIUS_PX

    image = row.grab().toImage()
    y = row.height() - 2
    run = []
    for x in range(QUEUE_ROW_RADIUS_PX + 2, row.width() - QUEUE_ROW_RADIUS_PX - 2):
        colour = image.pixelColor(x, y)
        run.append((colour.red(), colour.green(), colour.blue(), colour.alpha()))
    return run


def find_in_shell(window, cls, name: str):
    """Find a widget in the window tree OR in a stage card's parentless panel (DeckTile attaches on first open)."""
    from PySide6.QtWidgets import QWidget

    widget = window.findChild(cls, name)
    if widget is not None:
        return widget
    deck = window.findChild(QWidget, "pipelineDeck")
    for tile in (deck.tiles() if deck is not None else ()):
        panel = tile.panel()
        if panel is not None:
            widget = panel.findChild(cls, name)
            if widget is not None:
                return widget
    return None


def job_entry(name: str = "D:/videos/Clip.mkv"):
    """One queued job with every field a row and its caption band read: name, resolution, rate, pipeline, container."""
    return types.SimpleNamespace(
        inputFile=name,
        outputPath="D:/out/Clip.mkv",
        videoWidth=1920,
        videoHeight=1080,
        videoFps=30,
        videoFrameCount=900,
        modelScale=2,
        interpolateTimes=2,
        upscaleModelFile="upscale.pth",
        interpolateModelFile="interp.pth",
        state=None,
    )


def fake_unsaved_answers(monkeypatch, values):
    """Replace the prompt: answers are consumed in order, and the call count is the assertion."""
    from src.ui.tabs import SettingsTab as settings_tab_module

    calls: list[dict] = []

    def fake(*_args, **kwargs):
        calls.append(kwargs)
        return values.pop(0)

    monkeypatch.setattr(settings_tab_module, "ask_unsaved_settings", fake)
    return calls


def drop_block(block) -> None:
    """Close a test block the reader may already have unlinked, without upsetting the resource tracker."""
    if block is None:
        return
    try:
        block.close()
    except Exception:
        pass
    try:
        block.unlink()
    except FileNotFoundError:
        pass


def flatten_dict(obj: dict, prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for key, value in obj.items():
        dotted = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            out.update(_flatten(value, dotted))
        else:
            out[dotted] = value
    return out


def button_text(button) -> str:
    value = getattr(button, "_text", None)
    if isinstance(value, str) and value:
        return value
    try:
        return " ".join(region.text for region in button.regions() if getattr(region, "text", None))
    except Exception:
        return ""


def temp_settings(tmp_path):
    """The app's settings owner over a temp file, exactly as the window's owner constructs it."""
    from src.core.settings_store import Settings

    return Settings(
        settings_file=str(tmp_path / "settings.txt"),
        default_output_folder=str(tmp_path / "Videos"),
    )


def environ_get_calls(tree: ast.Module) -> list[ast.Call]:
    """Every `<something>.environ.get(...)` call (the body also uses the local alias `_os`)."""
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == "get" and isinstance(n.func.value, ast.Attribute)
            and n.func.value.attr == "environ"]


def theme_token(name: str):
    """The theme colour a token resolves to now - what the rail must be showing."""
    from sli_ui_toolkit.theme import ThemeManager

    return ThemeManager.get_instance().try_get_color(name)


def emitted_commands(controls):
    seen: list[tuple[object, object]] = []
    controls.commandRequested.connect(lambda command, value: seen.append((command, value)))
    return seen


def output_options(command: list[str]) -> list[str]:
    """Everything after the LAST input pair; an option there describes the output, not the pipe."""
    at = max(index for index, token in enumerate(command) if token == "-i")
    return command[at + 2:]


def process_tab_class():
    """`src.ui.tabs.ProcessTab`, imported on demand for the tests that build it."""
    from src.ui.tabs.ProcessTab import ProcessTab
    return ProcessTab


def clear_frozen_markers(monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)


def set_frozen_markers(monkeypatch, meipass="/opt/rve/_internal"):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", meipass, raising=False)


def toggle_preview_enabled(page) -> None:
    box = page.rve_settings_page._handles.preview_enabled
    box.setChecked(not box.isChecked())


def widget_type_label(widget) -> str:
    return "" if widget is None else f"{type(widget).__name__}:{widget.objectName()}"


def widget_short_label(widget) -> str:
    return "" if widget is None else (widget.objectName() or type(widget).__name__)


def parse_python_file(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def require_torch():
    return pytest.importorskip("torch")


def page_viewport(page):
    return page.pageScroll.viewport()


# recursive body alias: the moved `flatten_dict` body still calls its original name
_flatten = flatten_dict


# -- canonical navigation test helpers (L3 declaration-only RVE) ------------------------------------

def nav_layers(manager):
    """Snapshot of the manager's live canonical layers (bottom-to-top)."""
    return list(manager.layers)


def nav_cleanup_layers(manager, before):
    """Pop every canonical layer this test added, top-first."""
    for layer in reversed(list(manager.layers)):
        if layer not in before:
            manager.pop_layer(layer)


def nav_page_regions(page):
    """The canonical regions a page builder or page widget declares."""
    getter = getattr(page, "navigation_regions", None)
    return list(getter() or ()) if callable(getter) else []


def nav_region(regions, region_id):
    for item in regions:
        if item.id == region_id:
            return item
    return None


def nav_region_rows(page_or_regions, region_id):
    """Resolve one declared region's usable NavigationControl rows (the canonical row data)."""
    from src.ui.navigation.page_navigation import resolve_region_rows

    regions = page_or_regions if isinstance(page_or_regions, (list, tuple)) else nav_page_regions(page_or_regions)
    item = nav_region(regions, region_id)
    return resolve_region_rows(item) if item is not None else []


def nav_owning_rows(page_or_regions):
    from src.ui.navigation.page_navigation import owning_rows

    regions = page_or_regions if isinstance(page_or_regions, (list, tuple)) else nav_page_regions(page_or_regions)
    return owning_rows(regions)


def nav_flat_widgets(rows):
    return [control.widget for row in rows for control in row]


def declare_nav_page(manager, owner, page):
    """Declare one page's canonical base surface from its own region declaration."""
    from sli_ui_toolkit.managers import NavigationManager  # noqa: F401 - keeps this helper importable standalone

    return manager.declare_surface(owner, nav_page_regions(page), kind="base")
