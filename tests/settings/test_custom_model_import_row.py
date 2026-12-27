"""The custom-model import row belongs to the upscale stage card, not the Download page.

User report (2026-12-04), with a screenshot of the Download page: *this needs moving to the inference page, inside the
upscale window.*

The row was the Download page's (`src/ui/pages/download_page.py`: the "Import Custom Upscale Model" label plus the
PyTorch and NCNN buttons). It is an upscale input, so it now lives in the upscale stage's parameters card, in the
card's own plate style, one row under the model combo - and it stays operable whatever the stage switch says (the
app's rule since 2026-12-04, `src/ui/pages/stage_cards.py:keep_stage_cards_operable`).

What this pins:

1. the Download page no longer builds or shows the row;
2. both buttons are children of the upscale stage card (`upscaleStagePanel` -> `upscaleParamsCard` ->
   `generalUpscaleContainer`), with their object names, their texts and their size policy;
3. no stage flag hides or disables them;
4. their click path is still the window's one import dialog, followed by the catalogue refresh (the wiring is pinned
   in the glue's source; `tests/app/test_model_import_live.py` runs the handler itself).

Runs offscreen only. The card's look at 1.5/2.0 is `LIVE-PROOF WANTED`.
"""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")
if "cpuinfo" not in sys.modules:
    _cpuinfo = types.ModuleType("cpuinfo")
    _cpuinfo.get_cpu_info = lambda *a, **k: {"brand_raw": "unknown"}
    sys.modules["cpuinfo"] = _cpuinfo

from sli_ui_toolkit.widgets import Button  # noqa: E402
from PySide6.QtWidgets import QWidget  # noqa: E402

from src.ui.pages.download_page import DownloadPagePage  # noqa: E402
from src.ui.pages.general_settings import GeneralSettingsPage  # noqa: E402
from src.ui.pages.handles import GeneralSettingsHandles  # noqa: E402
from src.ui.pages.stage_cards import STAGE_CARDS, keep_stage_cards_operable  # noqa: E402

IMPORT_BUTTONS = ("selectPytorchCustomModel", "selectNCNNCustomModel")

#: The two strings the row used to carry; neither is the Download page's any more.
IMPORT_TEXTS = ("Import Custom Upscale Model", "Select Model (NCNN/.bin+.param)",
                "Select Model (PyTorch/TensorRT/.pth)")


# --- fixtures ----------------------------------------------------------------------------------------------------


@pytest.fixture()
def download(qapp):
    built = DownloadPagePage()
    root = built.build()
    built._test_root = root
    yield built
    root.deleteLater()


@pytest.fixture()
def general(qapp):
    built = GeneralSettingsPage()
    root = built.build()
    built._test_root = root
    yield built
    root.deleteLater()


def _visible_texts(widget) -> list[str]:
    from PySide6.QtWidgets import QWidget

    return [child.text() for child in widget.findChildren(QWidget) if callable(getattr(child, "text", None))]


# --- 1. the Download page no longer shows the row ----------------------------------------------------------------


def test_the_download_page_no_longer_builds_the_import_row(download):
    for name in IMPORT_BUTTONS:
        assert download.downloadPage.findChild(Button, name) is None, (
            f"{name} is still a descendant of the Download page")
    texts = _visible_texts(download.downloadPage)
    leaked = [text for text in IMPORT_TEXTS if text in texts]
    assert not leaked, f"the Download page still shows the import row's text: {leaked}"


# --- 2. the row lives in the upscale card, one level under the model combo ---------------------------------------


def test_both_buttons_are_children_of_the_upscale_stage_card(general):
    panel = general.pipelineDeck.tile("upscale").panel()
    assert panel.objectName() == "upscaleStagePanel"
    for name in IMPORT_BUTTONS:
        button = panel.findChild(Button, name)
        assert button is not None, f"{name} is not in the upscale stage panel at all"
        assert panel.isAncestorOf(button), f"{name} is not inside the upscale stage panel"
        assert general.generalUpscaleContainer.isAncestorOf(button), (
            f"{name} is not in the card's parameters container (the panel that holds the model combo)")
        assert button._text, f"{name} lost its text"
        # A row button: width from its text, height fixed (the policy the Download row stated).
        from PySide6.QtWidgets import QSizePolicy
        assert button.sizePolicy().verticalPolicy() == QSizePolicy.Policy.Fixed


def test_the_import_row_sits_under_the_model_combo(general):
    """One row, directly below the combo: the card's layout order is combo, import, scale."""
    layout = general.generalUpscaleContainer.layout()
    assert layout.itemAt(0).widget() is general.widget, "the model combo row is no longer the card's first row"
    assert layout.itemAt(1).layout() is general.customModelImportRow, (
        "the import row is not the one right under the model combo")
    assert layout.itemAt(2).widget() is general.widget_42, "the scale row moved"


# --- 3. no stage flag hides or disables the row -------------------------------------------------------------------


def _handles_for(general):
    """A handle group over the real widgets, for `keep_stage_cards_operable` (it takes the typed edge).

    The Advanced page's two cards are part of the same rule and are not this page's widgets, so they are stand-ins.
    """
    values = {name: getattr(general, name) for name in GeneralSettingsHandles.__dataclass_fields__}
    advanced = types.SimpleNamespace(interpolateContainer_2=QWidget(), upscaleContainer=QWidget())
    return types.SimpleNamespace(general=SimpleNamespace(**values), advanced=advanced)


def test_the_stage_switch_neither_hides_nor_disables_the_import_buttons(general):
    general.upscaleCheckBox.setChecked(False)
    keep_stage_cards_operable(_handles_for(general))
    for name in IMPORT_BUTTONS:
        button = getattr(general, name)
        assert button.isEnabled(), f"{name} is disabled while upscale is off"
        assert not button.isHidden(), f"{name} is hidden while upscale is off"
    assert general.generalUpscaleContainer.isEnabled()


def test_the_upscale_card_is_one_of_the_cards_the_rule_covers():
    """The rule's own table must keep naming the card this row lives in."""
    assert ("general", "generalUpscaleContainer") in STAGE_CARDS


# --- 4. the buttons' effect is the window's single import, then the refresh ----------------------------------------


def test_the_glue_wires_both_buttons_to_the_one_import_and_refresh():
    """The click path is not re-implemented per page: `_importCustomModel` calls the window's dialog, then refresh.

    Read from the shipped glue source (the method bodies are exercised for real in
    `tests/app/test_model_import_live.py`): both handles are connected, and the handler is the two calls below.
    """
    source = (ROOT / "src" / "ui" / "tabs" / "ProcessTab.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    process_tab = next(node for node in tree.body
                       if isinstance(node, ast.ClassDef) and node.name == "ProcessTab")
    handler = next(node for node in process_tab.body
                   if isinstance(node, ast.FunctionDef) and node.name == "_importCustomModel")
    body = ast.get_source_segment(source, handler)
    assert "self.parent.importCustomModel(format)" in body
    assert "self.refreshModels()" in body

    connected = [node for node in ast.walk(process_tab)
                 if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "connect"
                 and isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "clicked"
                 and isinstance(node.func.value.value, ast.Attribute)
                 and node.func.value.value.attr in IMPORT_BUTTONS]
    assert {node.func.value.value.attr for node in connected} == set(IMPORT_BUTTONS), (
        "the glue does not connect both import buttons")
