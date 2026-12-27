"""The General tab's two inline button pairs state ONE width rule, and the custom-model row is two lines.

User report, 2026-12-05 (two screenshots, one of the settings column, one of the upscale card):

* *"у этих инлайнов разная логика настройки своей ширины"* - the input pair ("Select Input File" + "Batch Select") and
  the output pair ("Select Output Folder" + "Open Output Folder") each split a row two ways, but they built that split
  differently: the input row stated `spacing=4` through `scale_layout`, the output row left the toolkit's default 6,
  and the two path fields below them carried different width ceilings (1000 vs 10000), so above a 1000 px column the
  input field stopped short of the pair above it while the output field did not.
* *"очень странная политика по тексту и ширине этих кнопок - нужно её приравнять к остальным кнопкам"* - the
  custom-model row put "Import Custom Upscale Model" and two long model buttons on one line, so the label elided and
  both buttons clipped their own captions ("Select Model (PyT", "Select Model (NC"). The user asked for the controls
  one line down and for the same text/width policy as the page's other buttons.

What this module pins, and why each assertion is a geometry comparison rather than a number:

* **the two pairs are the same split.** At 1.0 and 2.0 the input pair's two button rects, its gutter and its row width
  are compared to the output pair's - not to any literal - so a future edit to one row alone fails here. Both buttons
  of a pair are equal shares and both rows fill their container; the gutter is the layout's own stated spacing.
* **each path field spans exactly the pair above it.** The field's width is compared to its own container's, at both
  factors, which is what "the URL/field below spans the pair's width" means (the input's 1000 px ceiling is gone).
* **the custom-model label owns its line and is not elided.** It is the line's only occupied widget, it ends above the
  first button, its caption is the full catalogue string, and it wraps rather than ellipses when the card is narrower
  than the words.
* **the custom-model pair follows the page's pair policy.** Width from the caption (`Minimum`), equal shares when both
  captions fit one line, and the card's own inner width (never less) when they do not - measured from the pair's layout
  geometry, so a wide window and the narrow settings column are the same assertion.
* **the pair wraps at the card's width, not at a literal.** The same page at a 900 px and a 470 px root: the wide card
  holds both captions on one line, the narrow one puts them one per line, and in both cases no button is narrower than
  the line it was given.

Runs offscreen only. The look of the two rows at 1.5/2.0 on a real window is `LIVE-PROOF WANTED` in the cell's
`DONE.md`.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")
for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

from PySide6.QtWidgets import QApplication  # noqa: E402

from src.ui.text import i18n
from src.ui.text.typography import apply_control_fonts  # noqa: E402
from src.ui.pages.general_settings import (  # noqa: E402
    GeneralSettingsPage,
    PipelineFacts,
    PipelineStage,
)

FACTORS = (1.0, 2.0)

PLAN = PipelineFacts(
    stages=(
        PipelineStage("Interpolate", True, "rife-v4.26", 2),
        PipelineStage("Decompress", False),
        PipelineStage("Denoise", True, "drunet_color.pth"),
        PipelineStage("Deblur", False),
        PipelineStage("Upscale", True, "2x-Custom-Anime(1).pth", 2, 2),
    ),
    backend="tensorrt", preset="fast", reuse=True, by_cel=True,
    slomo=True, ensemble=True, dynamic_flow=False,
)

#: The two captions the custom-model row must show in full (the button's own text, never a truncated copy).
CUSTOM_CAPTIONS = {
    "selectPytorchCustomModel": "Select Model (PyTorch/TensorRT/.pth)",
    "selectNCNNCustomModel": "Select Model (NCNN/.bin+.param)",
}


def _settle(qapp, rounds: int = 12) -> None:
    for _ in range(rounds):
        qapp.processEvents()


@pytest.fixture()
def language(qapp):
    """The real i18n module, configured in English and restored afterwards."""
    before = i18n.current_language()
    i18n.configure_i18n("en")
    yield i18n
    i18n.emit_language_changed(before)
    i18n.configure_i18n(before)


def _page(qapp, language, *, factor: float = 1.0, width: int = 900) -> GeneralSettingsPage:
    """A real General page at ``factor``, built and shown, with the upscale stage's card open.

    The custom-model row lives in that card (`generalUpscaleContainer`), and a closed deck gives every child a
    placeholder geometry, so the card is opened before anything is measured - the state the user's screenshot shows.
    """
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from sli_ui_toolkit.managers import UiScale

    UiScale.get_instance().set_factor(factor)
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    page = GeneralSettingsPage()
    root = page.build()
    i18n.install(root)
    # The shell pins every toolkit control to CONTROL_PX through apply_control_fonts(window); a standalone page
    # otherwise inherits the 12 pt body cascade, which the wider default face (Fira Mono Medium) pushes past half of
    # the 900 px root at 2.0 and splits the output pair 432/410 instead of two equal shares.
    apply_control_fonts(root)
    root.resize(width, 1500)
    root.show()
    _settle(qapp)
    page.set_pipeline(PLAN)
    _settle(qapp, 6)
    page.pipelineDeck.open("upscale")
    _settle(qapp)
    page._test_root = root  # keep the root alive for the duration of the test
    return page


def _pair(page, kind: str):
    """`(container, first, second)` of one inline pair - the two rows the user compared."""
    if kind == "input":
        return page.inputFileContainer, page.inputFileSelectButton, page.batchSelectButton
    return page.outputFileContainer, page.outputFileSelectButton, page.openOutputFolderButton


def _gap(first, second) -> int:
    """The gutter between two widgets laid out side by side, read off their rects (never a spacing getter)."""
    return second.x() - (first.x() + first.width())


def _split(page, kind: str) -> tuple[int, int, int, int]:
    """`(row width, first width, second width, gutter)` for one row - the shape both pairs must share."""
    container, first, second = _pair(page, kind)
    return container.width(), first.width(), second.width(), _gap(first, second)


# --- 1. the two inline pairs state ONE width rule ----------------------------------------------------


@pytest.mark.parametrize("factor", FACTORS)
def test_the_two_inline_pairs_state_one_width_rule(factor, language, qapp):
    """Row-to-row: the same container, the same two shares and the same gutter in both pairs."""
    page = _page(qapp, language, factor=factor)

    input_split = _split(page, "input")
    output_split = _split(page, "output")
    assert input_split == output_split, (
        f"the input pair is {input_split} and the output pair is {output_split} at factor {factor} - "
        "the two rows state different width rules")
    assert input_split[0] > 0 and input_split[1] > 0, "the pair was never laid out (a placeholder width)"

    # Both shares are equal and both fill the row: two equal shares plus the gutter is the row's whole width.
    row_width, first_width, second_width, gap_px = input_split
    assert abs(first_width - second_width) <= 1, (
        f"the pair is not two equal shares: {first_width} vs {second_width} at factor {factor}")
    assert first_width + second_width + gap_px == row_width, (
        f"the pair does not fill its row: {first_width}+{second_width}+{gap_px} != {row_width}")


@pytest.mark.parametrize("factor", FACTORS)
def test_each_path_field_spans_the_pair_above_it(factor, language, qapp):
    """The field below each pair is exactly the pair's width - the input's old 1000 px ceiling is gone."""
    page = _page(qapp, language, factor=factor)

    for kind, field in (("input", page.inputFileText), ("output", page.outputFileText)):
        container, _first, _second = _pair(page, kind)
        assert field.width() == container.width(), (
            f"the {kind} field is {field.width()} px inside its {container.width()} px pair at factor {factor}: "
            "it stops short of the row it describes")


@pytest.mark.parametrize("factor", FACTORS)
def test_the_pair_gutter_is_the_layouts_own_stated_spacing(factor, language, qapp):
    """The gutter the eye sees is the gutter the layout states - one stated number, not one literal and one default."""
    page = _page(qapp, language, factor=factor)

    for kind, layout in (("input", page.horizontalLayout_4), ("output", page.horizontalLayout_5)):
        container, first, second = _pair(page, kind)
        assert _gap(first, second) == layout.spacing(), (
            f"the {kind} pair's visible gutter is {_gap(first, second)} px but its layout states "
            f"{layout.spacing()} px at factor {factor}")


# --- 2. the custom-model row: the label owns its line, the pair is the line under it -------------------


@pytest.mark.parametrize("factor", FACTORS)
def test_the_custom_model_label_owns_its_line(factor, language, qapp):
    """The label ends above both buttons, carries the full catalogue caption, and wraps rather than eliding."""
    page = _page(qapp, language, factor=factor)
    label = page.customModelImportLabel
    buttons = [page.selectPytorchCustomModel, page.selectNCNNCustomModel]

    assert label.isVisible(), "the custom-model label is not on screen"
    assert label.text() == i18n.translate("ui.process.general_settings.label_import_custom_model", "en"), (
        "the label lost its caption")
    assert label.wordWrap(), (
        "the label does not wrap: in a card narrower than its words it would be silently elided with an ellipsis")
    assert label.geometry().bottom() < min(button.y() for button in buttons), (
        f"the label ({label.geometry().getRect()}) is not on its own line above the buttons "
        f"({[button.geometry().getRect() for button in buttons]}) at factor {factor}")


@pytest.mark.parametrize("factor", FACTORS)
def test_the_custom_model_pair_states_the_inline_pair_rule(factor, language, qapp):
    """One line when both captions fit it, one per line when they do not; always the full line, never a clipped share.

    The two captions are compared against the pair layout's OWN width (the card's inner line), so the assertion is the
    same at a wide window and at the settings column: a wide card holds both on one line with their full captions; a
    card narrower than the two puts one per line and each button takes the whole line, which is the explicit two-line
    layout the narrow column needs.
    """
    page = _page(qapp, language, factor=factor)
    layout = page.customModelButtonsLayout
    first, second = page.selectPytorchCustomModel, page.selectNCNNCustomModel

    for button, caption in ((first, CUSTOM_CAPTIONS["selectPytorchCustomModel"]),
                            (second, CUSTOM_CAPTIONS["selectNCNNCustomModel"])):
        key = ("ui.process.general_settings.button_select_model_pytorch"
               if button is first else "ui.process.general_settings.button_select_model_ncnn")
        assert i18n.translate(key, "en") == caption
        assert button._text == i18n.translate(key, "en"), (
            f"{button.objectName()} does not carry its full caption - it shows {button._text!r}")

    line_width = layout.geometry().width()
    assert line_width > 0, "the pair's line was never laid out"
    needed = first.sizeHint().width() + layout.spacing() + second.sizeHint().width()

    if needed <= line_width:
        assert first.y() == second.y(), (
            f"both captions fit the {line_width} px line ({needed} px needed) but the buttons are on two lines")
        assert abs(first.width() - second.width()) <= 1, "the pair is not two equal shares on its one line"
        for button in (first, second):
            assert button.width() >= button.sizeHint().width(), (
                f"{button.objectName()} is {button.width()} px for a {button.sizeHint().width()} px caption on a "
                "line that can hold it - the caption is clipped")
    else:
        assert first.y() != second.y(), (
            f"the captions need {needed} px on a {line_width} px line but the buttons share one line - "
            "one of them must be clipping its caption")
        for button in (first, second):
            assert button.width() >= min(button.sizeHint().width(), line_width), (
                f"{button.objectName()} is {button.width()} px on a {line_width} px line - it does not own the line")


def test_the_custom_model_pair_wraps_at_the_cards_own_width(language, qapp):
    """The same widgets wrap by measurement, not by a literal: a 900 px page keeps one line, the column stacks.

    This is the user's two screenshots in one test: the wide page has room for both captions under the label, the
    narrow settings column does not, and the buttons must not shrink into each other there.
    """
    wide = _page(qapp, language, factor=1.0, width=900)
    narrow = _page(qapp, language, factor=1.0, width=470)

    assert wide._custom_model_one_line is True, (
        "the wide page put the two captions on two lines although its card holds them")
    assert narrow._custom_model_one_line is False, (
        "the settings column put the two captions on one line although its card cannot hold them")

    wide_first, wide_second = wide.selectPytorchCustomModel, wide.selectNCNNCustomModel
    narrow_first, narrow_second = narrow.selectPytorchCustomModel, narrow.selectNCNNCustomModel
    assert wide_first.y() == wide_second.y(), "the wide page split a line that fits"
    assert narrow_first.y() != narrow_second.y(), "the narrow page kept both captions on one line"
    # The narrow pair still owns the whole line: neither button is squeezed into a share of it.
    assert abs(narrow_first.width() - narrow_second.width()) <= 1, (
        "the wrapped pair's two lines are not the same width")
    narrow_line = narrow.customModelButtonsLayout.geometry().width()
    assert narrow_line > 0, "the wrapped pair's line was never laid out"
    for button in (narrow_first, narrow_second):
        assert button.width() >= min(button.sizeHint().width(), narrow_line), (
            f"a wrapped button is {button.width()} px on a {narrow_line} px line - narrower than the line it was given")
