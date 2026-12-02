"""The bottom transport plate's gap to the splitter (owner, 2026-12-01).

    *"подложка у этого виджета почему-то вплотную прилегают к сплитеру - нужен пад"*

The plate (`widget_13`) used to be fixed to the FULL column width while `verticalLayout_21` had zero margins, so its
right edge painted flush against the splitter handle. The fix is one scaled DESIGN pad on the splitter side:
`_apply_column_widths` subtracts it from the LIVE column when stating the plate's width, so a narrow drag shrinks the
plate too instead of leaving it overflowing. The tab host above it keeps the full column (zero layout margins).
No second panel and no band under the controls return.

The assertions measure painted facts, not proxies: the plate's right edge, the strip's width, the layout's right margin
and the plate's own minimum width (the controls are not elided) at 1.0/1.5/2.0 and after the live column is narrowed.

Runs offscreen only: the rounded plate's look against the splitter at 1.5 is `LIVE-PROOF WANTED` in `DONE.md`.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

# Optional runtime imports the app pulls in; the same stubs `test_queue_preview_card.py` uses.
for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

from PySide6.QtWidgets import QWidget  # noqa: E402

from src.ui import i18n  # noqa: E402
from src.ui.layout_policy import PANE_GAP_PX, SIDE  # noqa: E402
from src.ui.pages.proc_page import ProcPagePage, TRANSPORT_PLATE_PAD_PX  # noqa: E402


@pytest.fixture()
def process_state():
    """Leave the process-wide factor and language where they were: the singleton outlives the test."""
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    scale = UiScale.get_instance()
    factor_before = scale.factor()
    language_before = i18n.current_language()
    yield scale
    scale.set_factor(factor_before)
    i18n.configure_i18n(language_before)


def _settle(qapp, rounds: int = 8) -> None:
    for _ in range(rounds):
        qapp.processEvents()


def _page(qapp, factor: float) -> ProcPagePage:
    """The real process page at `factor`, shown, with the plate in the column's side-mode flow."""
    from src.ui import toolkit_boot, toolkit_theme
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    UiScale.get_instance().set_factor(factor)
    i18n.configure_i18n("en")
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    page = ProcPagePage()
    root = page.build()
    i18n.install(root)
    root.resize(900, 900)
    root.show()
    _settle(qapp)
    # A 900 px viewport stacks the page at 2.0; the owner's screenshot is the side-mode column next to the splitter,
    # so state that flow explicitly instead of depending on the viewport's layout decision.
    page._apply_render_row(SIDE)
    _settle(qapp)
    page._test_root = root  # keep the root alive for the duration of the test
    return page


@pytest.mark.parametrize("factor", (1.0, 1.5, 2.0))
def test_the_plate_stops_a_scaled_pad_short_of_the_splitter(qapp, process_state, factor):
    """The plate's right edge is separated from the strip by the scaled design pad, even on the narrowest column.

    The driven widths are the product's OWN (2026-12-02): the column the policy gave at this factor and
    `_column_floor_px()`, the narrowest column the splitter can produce. The retired pair was 300/240 at every factor -
    a column the merged card cannot hold at 2.0 (its own minimum there is 270 px: the two 118/72 px buttons plus the
    card's insets and one row gap), so the "narrow" case had stopped describing a state the product can reach.
    """
    from sli_ui_toolkit.ui.managers.ui_scale import scaled_px

    # The pad reuses the policy's own inter-pane gap instead of inventing a second design number.
    assert TRANSPORT_PLATE_PAD_PX == PANE_GAP_PX
    page = _page(qapp, factor)
    pad = scaled_px(TRANSPORT_PLATE_PAD_PX)
    strip, plate = page.bottomMenuSubContainer, page.widget_13
    floor = page._column_floor_px()
    assert floor >= plate.minimumSizeHint().width(), (
        f"the splitter's floor at {factor} is {floor} px but the merged card needs {plate.minimumSizeHint().width()} px "
        "- the transport controls would be elided at the narrowest column the product can produce")

    for column in (page.policy_column, floor):
        page._apply_column_widths(column)
        _settle(qapp)
        applied = strip.width()
        assert applied == min(column, page.processContainer.width()), (
            f"the strip does not follow the splitter column: asked {column}, applied {applied}")
        assert page.verticalLayout_21.contentsMargins().right() == 0, "the gap belongs to the plate, not the tab host"
        assert plate.pos().x() == 0, "the plate keeps the strip's left edge"
        assert plate.width() == applied - pad, "the plate is one scaled pad narrower than the strip"
        assert applied - (plate.pos().x() + plate.width()) == pad, "the splitter-side gap is real"
        assert plate.width() <= applied, "a narrow column must not leave an overflowing plate"
        assert plate.width() >= plate.minimumSizeHint().width(), "the transport controls are elided"

    # No second background panel and no band under the controls: the strip still holds exactly its two original
    # panels - the tab host and the one rounded transport plate.
    panels = [child for child in strip.children()
              if isinstance(child, QWidget) and hasattr(child, "background_token")]
    assert sorted(panel.objectName() for panel in panels) == ["widget_13", "widget_2"]
