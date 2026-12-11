"""The transport row is its own rounded plate, sized to its controls - not a square band with dead space.

(2026-11-28) Before: the visible backing was the
COLUMN BODY's `dialog.background` (`bottomMenuSubContainer`), a full-height square panel that showed a band under the
row, plus an empty `progressDetail` caption line that reserved a whole line of height while the app was idle. After: no
fill on the column body, the row (`widget_13`) wears the rounded plate itself, it cannot stretch - and the caption line
is GONE, not hidden: the run card already states those numbers (measured 2026-11-28).

**2026-12-02 - the row IS the run card.** The owner merged the card and the transport (mockup
(mockup `projects/rve/docs/design/mockups/panel-2026-12-02/panel.html`): the plate now holds the frame counter and
remaining-time caption on
one row, the ONE progress bar on the next, and the transport's play/kill buttons beside fps/status/elapsed on the third.
The plate's own look did not change (same `dialog.background` token, same design radius, same column anchor); its height
is still its content's, which is now three rows instead of one. The numbers below are measured on the real shell: the
plate radius is the same 10 design px the video-info card uses, and the height is the card's own composition -
`2 * inset + counters + gap + bar + gap + foot` (115 px at 1.0, where it was 9 + 55 + 9 = 73 before the merge).
**2026-12-09 - the row shows the shell's page plate.** The launch block stopped wearing a plate of its own, and the
page-level `processPlate` was retired: one rounded `surface.page` plate in the shell now sits under the page stack,
and every page (including Process) paints nothing. The row shows that one plate through; its geometry, radius and
three-row composition are unchanged.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

# The app and the backend both own a `src` namespace package; the suite's conftest puts the backend first. `ProcessTab`
# needs the APP's `src.constants`, so the app root goes first for this module (the same pattern as
# `test_process_readouts_language.py`).
_ROOT = str(Path(__file__).resolve().parents[2])
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

# The app's optional runtime imports: stub them ONLY when the interpreter does not have them.
try:  # pragma: no cover - the branch taken depends on the interpreter
    import cpuinfo  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    _cpuinfo = types.ModuleType("cpuinfo")
    _cpuinfo.get_cpu_info = lambda *args, **kwargs: {}
    sys.modules["cpuinfo"] = _cpuinfo
try:  # pragma: no cover
    import pypresence  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    _presence = types.ModuleType("pypresence")
    _presence.Presence = object
    sys.modules["pypresence"] = _presence

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

from PySide6.QtWidgets import QMainWindow, QSizePolicy  # noqa: E402

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from src.ui.tabs.ProcessTab import ProcessTab  # noqa: E402
from src.ui.pages.proc_page import CONTENT_PLATE_TOKEN  # noqa: E402
from src.ui.pages.proc_page import TRANSPORT_PLATE_RADIUS_PX  # noqa: E402

# Leave the suite's path order as it was (the app modules are imported and bound now).
sys.path[:] = _ORIGINAL_SYS_PATH


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _settle(qapp, rounds: int = 3) -> None:
    for _ in range(rounds):
        qapp.processEvents()


def _shell(qapp, *, show: bool = True):
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from src.ui.shell.window import MainWindowShell

    UiScale.get_instance().set_factor(1.0)
    i18n.configure_i18n("en")
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    window = QMainWindow()
    shell = MainWindowShell()
    shell.build(window)
    if show:
        window.resize(1163, 900)
        window.show()
        _settle(qapp)
    else:
        _settle(qapp)
    return shell, window


def test_the_row_sits_on_the_column_one_content_plate(qapp):
    """One rounded content plate carries the tab strip, the tab's content and the inference controls.

    The plate lives on the column's container (`bottomMenuSubContainer`), not on the row: the owner asked for the block
    to be a continuation of the content's plate rather than a card of its own, so the row paints nothing and the plate
    above it is rounded at both ends.
    """
    from sli_ui_toolkit.ui.managers.ui_scale import scaled_px

    shell, window = _shell(qapp)
    try:
        page = shell.procPage_page
        row = page.widget_13
        body = page.bottomMenuSubContainer

        assert body.background_token() == CONTENT_PLATE_TOKEN, (
            "the column's container wears the content plate token, which is switched off for now (owner, 2026-12-09)")
        assert body.radius() > 0, "the radius stays so the plate can be switched back on without a second edit"
        assert row.background_token() is None, (
            "the original's transport sits ON the column (#16191d); a card here is a surface it does not have")
        assert page.widget_2.background_token() is None, (
            "the tab content is on the same plate, so it must not paint its own")
        assert shell.page_plate.background_token() == "surface.page", "the shell's page plate is the one surface"
        assert page.procPage.background_token() is None, "the page paints nothing; the shell plate shows through"
        assert row.radius() == scaled_px(TRANSPORT_PLATE_RADIUS_PX) == scaled_px(10), (
            f"the plate family's radius must stay the design 10 resolved through UiScale, got {row.radius()}")
    finally:
        window.close()


def test_the_row_cannot_stretch_to_swallow_the_columns_leftover_height(qapp):
    """A stretched row is dead padding under a control; the trailing stretch takes that space instead.

    Since the 2026-12-02 merge the plate's height is THREE rows (counter line, bar, transport/readouts), so the pin is
    the composition rather than the old "9 + 55 + 9": each part is measured on the live card, and the sum has to be the
    hint. A fourth row, or a row that stopped hugging its content, breaks the sum; a plate that stretched would still
    break the policy check above it.
    """
    from sli_ui_toolkit.ui.managers.ui_scale import scaled_px

    from src.ui.pages.general_settings import INFO_BAR_HEIGHT_PX, INFO_CARD_INSET_PX, INFO_RUN_GAP_PX

    shell, window = _shell(qapp)
    try:
        page = shell.procPage_page
        row = page.widget_13
        general = page.generalSettings_page
        assert row.sizePolicy().verticalPolicy() == QSizePolicy.Policy.Fixed, (
            "the row's height is its controls' height, not the column's leftover space")
        expected = (2 * scaled_px(INFO_CARD_INSET_PX) + general.infoRunCounters.sizeHint().height()
                    + scaled_px(INFO_RUN_GAP_PX) + scaled_px(INFO_BAR_HEIGHT_PX)
                    + scaled_px(INFO_RUN_GAP_PX) + general.infoRunFoot.sizeHint().height())
        assert row.sizeHint().height() == expected, (
            f"the merged card's hint is {row.sizeHint().height()} px, its three rows compose {expected} px "
            f"(insets {2 * scaled_px(INFO_CARD_INSET_PX)} + counters {general.infoRunCounters.sizeHint().height()} "
            f"+ gap {scaled_px(INFO_RUN_GAP_PX)} + bar {scaled_px(INFO_BAR_HEIGHT_PX)} "
            f"+ gap {scaled_px(INFO_RUN_GAP_PX)} + transport row {general.infoRunFoot.sizeHint().height()})")
        # A ceiling as well: the merge added exactly two rows, and a third one appearing under the controls would be a
        # different card than the one the owner asked for.
        assert row.sizeHint().height() <= 2 * scaled_px(INFO_CARD_INSET_PX) + 3 * scaled_px(40), (
            f"the card hint grew to {row.sizeHint().height()} px - more rows than the mockup's three")
    finally:
        window.close()


def test_the_row_stays_anchored_to_the_columns_bottom(qapp):
    """The row is the LAST item of the column, with the leftover space above it.

(2026-11-28) the first cut of the plate wave put the
    stretch AFTER the row, so the row rode up under the info card and the column's empty space sat below it. The
    anchor is a layout fact, so it is pinned as one: the row's index is the last, and a stretch precedes it.
    """
    from src.ui.layout.layout_policy import STACK

    shell, window = _shell(qapp)
    try:
        page = shell.procPage_page
        layout = page.bottomMenuSubContainer.layout()
        row = page.widget_13

        # The row's CELL is the column's last item: the plate itself sits in `renderRowBox`, the layout whose right
        # margin is the pane gap, and that box is what stands last in the column's flow (since 2026-12-02 the plate's
        # width is the cell's, not a number copied from the pane).
        assert page.renderRowBox.indexOf(row) >= 0, "the plate is not in the row's cell"
        last = layout.itemAt(layout.count() - 1)
        assert last is not None and last.layout() is page.renderRowBox, (
            "the transport row must be the column's last item, not a middle one")
        # The leftover height belongs to the SETTINGS BLOCK (2026-11-28: the content area did not stretch down
        # to the row), so the layout states it on that widget; a spacer would leave the content at its hint and put
        # the empty band between the settings and the row.
        assert not [i for i in range(layout.count()) if layout.itemAt(i).spacerItem() is not None], (
            "no spacer: the settings block itself takes the stretch")
        assert layout.stretch(layout.indexOf(page.widget_2)) == 1, (
            "the settings block must carry the column's stretch factor")

        # The stacked round-trip (the row moves into the sticky footer and back) must not lose the anchor: it used to
        # re-insert at index 1, which would put the row before the stretch.
        page._apply_render_row(STACK)
        page._apply_render_row("side")
        _settle(qapp)
        last = layout.itemAt(layout.count() - 1)
        assert page.renderRowBox.indexOf(row) >= 0 and last is not None and last.layout() is page.renderRowBox, (
            "returning from stacked mode must append the row, not insert it above the stretch")
    finally:
        window.close()
