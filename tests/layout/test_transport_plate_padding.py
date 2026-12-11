"""The bottom transport plate's gap to the splitter (2026-12-01).

    *"подложка у этого виджета почему-то вплотную прилегают к сплитеру - нужен пад"*

The plate (`widget_13`) used to be fixed to the FULL column width while `verticalLayout_21` had zero margins, so its
right edge painted flush against the splitter handle. The fix is one scaled DESIGN pad on the splitter side, and since
2026-12-02 it is a LAYOUT fact rather than a width statement: the plate lives in `renderRowBox`, whose right margin is
the pad, and its own `Ignored` policy takes whatever cell that leaves. So a narrow pane shrinks the plate with it -
nothing has to be re-stated after a gesture, and no number is copied from the pane. The tab host above it keeps the full
column (the pad belongs to the row, not to the strip). No second panel and no band under the controls return.

The assertions measure painted facts, not proxies: the plate's right edge, the strip's width, the layout's right margin
and the plate's own minimum width (the controls are not elided) at 1.0/1.5/2.0 and after the live column is narrowed.
The column is driven the way the product drives it - a splitter move to the policy's column and then to the column's
own floor - because the page no longer has a method that states a width of its own.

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

from src.ui.text import i18n
from src.ui.layout.layout_policy import BODY_INSET_PX, PANE_GAP_PX, SIDE  # noqa: E402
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


#: A root wide enough for the SIDE layout at each factor (the policy needs the column's desired width + the preview's
#: 320 px floor + the 24 px side cost). At 2.0 a 900 px root stacks, and a stacked page has the boundary under the
#: column - the pad-to-splitter case does not exist there.
ROOT_WIDTH = {1.0: 900, 1.5: 1200, 2.0: 1400}


def _page(qapp, factor: float) -> ProcPagePage:
    """The real process page at `factor`, shown, with the plate in the column's side-mode flow."""
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    UiScale.get_instance().set_factor(factor)
    i18n.configure_i18n("en")
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    page = ProcPagePage()
    root = page.build()
    i18n.install(root)
    root.resize(ROOT_WIDTH[factor], 900)
    root.show()
    _settle(qapp)
    assert page.layout_mode == SIDE, f"the fixture stacks at {factor}; the pad case needs the side column"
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

    splitter = page.preview_splitter
    extent = page.pageScroll.viewport().width() - BODY_INSET_PX
    for column in (page.policy_column, floor):
        # The product's own drive: the splitter states the column, and the page records it as the user's choice.
        splitter.setSizes([column, max(1, extent - splitter.handleWidth() - column)])
        page._on_split_moved(column, 1)
        _settle(qapp)
        applied = strip.width()
        assert applied == page.processContainer.width(), (
            f"the strip is {applied} px for a {page.processContainer.width()} px pane")
        assert applied <= column, f"the strip is wider than the column the splitter was asked for ({column} px)"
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
