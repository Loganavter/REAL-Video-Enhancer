"""Real-key ``NavProbe`` walks over the app's other pages.

Each page is built by its own ``build()``, installed with i18n, shown offscreen and registered the way the
shell registers a current page: one ``ToolbarRowsSection`` over the widget's ``nav_rows`` provider plus
``decorate_navigation(section)`` where the page declares it. The toolkit's
``sli_ui_toolkit.devtools.nav_probe.NavProbe`` presses real ring keys from the page's entry and judges
each landing after quiescence (RVE NAVIGATION §0-§6, toolkit NAVIGATION §19).

Per page the assertions are contract facts, not a frozen list of names:

* the entry is visible and every ring edge lands on a visible target (no ``off-window``/``clipped``/
  ``not-scrolled``/``occluded`` finding);
* focus settles after quiescence (no ``focus-fight``) and every enabled visible control is reached
  (``reachability`` true, ``unreached`` empty);
* visible-but-disabled controls are the page's exact documented runtime-data set;
* the walk moved at least a meaningful number of edges/controls so an empty page cannot pass vacuously;
* where the page has nested islands/deck containers, they record an executable exit (no ``trap``).

The Logs page and the standalone Render Queue tab each declare one row slot (a terminal console pane and
the queue table island). A standalone root has no neighbour row to move to, so those two tests assert the
exact single-surface identity; their host Process-page walks (Logs tab and Render Queue tab current) prove
the movement and the island/pane exit in the real host context.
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
    try:  # pragma: no cover - depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from qt_test_helpers import install_toolkit as _toolkit  # noqa: E402
from qt_test_helpers import settle_rounds_8 as _settle  # noqa: E402
from qt_test_helpers import (nav_cleanup_layers, nav_flat_widgets, nav_owning_rows,  # noqa: E402
                             nav_page_regions)

from sli_ui_toolkit.devtools.nav_probe import NavProbe  # noqa: E402
from sli_ui_toolkit.managers import NavigationManager  # noqa: E402


_BUILT_ROOTS: list[QWidget] = []

#: Findings that mean a focus target is unusable or an island has no way out.
FORBIDDEN_FINDINGS = frozenset({
    "off-window", "clipped", "not-scrolled", "occluded", "focus-fight", "trap",
})

#: Runtime-data disabled controls per page, named exactly as NavProbe labels them:
#: - settings: Apply starts disabled until a setting row is edited (settings_page.py build());
#: - process: the output path controls are disabled until an input video is loaded.
SETTINGS_DISABLED = frozenset({"Button#applySettingsBtn"})
PROC_DISABLED = frozenset({
    "Button#outputFileSelectButton",
    "Button#openOutputFolderButton",
    "CustomLineEdit#outputFileText",
})


@pytest.fixture
def nav_cleanup(qapp):
    """Remove only the sections these tests register and close every page root they built."""
    manager = NavigationManager.get_instance()
    before = list(manager.layers)
    yield manager
    nav_cleanup_layers(manager, before)
    while _BUILT_ROOTS:
        root = _BUILT_ROOTS.pop()
        try:
            root.close()
            root.deleteLater()
        except RuntimeError:
            pass
    qapp.processEvents()


def _register(qapp, manager, root, *, size: tuple[int, int], tag: str):
    """Install i18n, show, settle, and register the shell's single section over ``root``."""
    from src.ui.text import i18n

    i18n.install(root)
    root.resize(*size)
    root.show()
    _settle(qapp, 8)
    node = manager.declare_surface(root, nav_page_regions(root), kind="base")
    _settle(qapp, 4)
    _BUILT_ROOTS.append(root)
    return node


# --- page builders -----------------------------------------------------------------------------


def _home(qapp, manager):
    from src.ui.pages.home_page import HomePagePage

    _toolkit(qapp)
    builder = HomePagePage()
    root = builder.build()
    section = _register(qapp, manager, root, size=(1000, 800), tag="walk-home")
    return builder, root, section


def _logs(qapp, manager):
    from src.ui.pages.logs_page import LogsPage

    _toolkit(qapp)
    builder = LogsPage()
    root = builder.build()
    section = _register(qapp, manager, root, size=(1000, 800), tag="walk-logs")
    return builder, root, section


def _settings(qapp, manager):
    from src.ui.pages.settings_page import SettingsPagePage

    _toolkit(qapp)
    builder = SettingsPagePage()
    root = builder.build()
    section = _register(qapp, manager, root, size=(900, 900), tag="walk-settings")
    return builder, root, section


def _download(qapp, manager):
    from src.ui.pages.download_page import DownloadPagePage

    _toolkit(qapp)
    builder = DownloadPagePage()
    root = builder.build()
    section = _register(qapp, manager, root, size=(1000, 900), tag="walk-download")
    return builder, root, section


def _advanced(qapp, manager):
    from src.ui.pages.advanced_settings import AdvancedSettingsPage

    _toolkit(qapp)
    builder = AdvancedSettingsPage()
    root = builder.build()
    section = _register(qapp, manager, root, size=(900, 900), tag="walk-advanced")
    return builder, root, section


def _encoder(qapp, manager):
    from src.ui.pages.encoder_options import EncoderOptionsPage

    _toolkit(qapp)
    builder = EncoderOptionsPage()
    root = builder.build()
    section = _register(qapp, manager, root, size=(900, 900), tag="walk-encoder")
    return builder, root, section


def _queue(qapp, manager):
    from src.ui.pages.render_queue_tab import RenderQueueTabPage

    _toolkit(qapp)
    builder = RenderQueueTabPage()
    root = builder.build()
    # The table's focusable controls are its row buttons, so the walk needs queued rows (an empty queue
    # has only the table widget itself and cannot prove movement).
    builder.renderQueueListWidget.set_rows(["clip.mkv", "two.mkv", "three.mkv"])
    section = _register(qapp, manager, root, size=(1000, 900), tag="walk-queue")
    return builder, root, section


def _proc(qapp, manager, *, tab_index: int | None = None):
    from src.ui.pages.proc_page import ProcPagePage

    _toolkit(qapp)
    builder = ProcPagePage()
    root = builder.build()
    if tab_index == 2:
        builder.renderQueueTab_page.renderQueueListWidget.set_rows(["clip.mkv", "two.mkv", "three.mkv"])
        builder.processSettingsContainer.setCurrentIndex(2)
    elif tab_index == 3:
        builder.logs_page.renderOutput.setPlainText("\n".join(f"line {i}" for i in range(200)))
        builder.processSettingsContainer.setCurrentIndex(3)
    section = _register(qapp, manager, root, size=(1400, 1000), tag="walk-proc")
    return builder, root, section


def _proc_traps(builder) -> dict[str, QWidget]:
    return {
        "pipeline-deck": builder.generalSettings_page.pipelineDeck,
        "render-queue": builder.renderQueueTab_page.renderQueueListWidget,
        "preview-column": builder.previewColumn,
    }


# --- probe + assertions ------------------------------------------------------------------------


def _walk(qapp, root, *, entry=None, traps=None, budget: int = 400):
    probe = NavProbe(QApplication.instance(), root, Qt, QTest)
    probe.quiesce()
    resolved = probe.entry_of(root) if entry is None else entry
    assert resolved is not None, "the surface has no visible entry control"
    report = probe.walk(root, resolved, budget=budget, traps=traps)
    return resolved, report


def _check_report(report, *, disabled=frozenset(), min_controls: int, min_moved: int) -> None:
    summary = report.summary()
    assert report.entry is not None, summary
    assert report.invariants.get("entry-visible") is True, summary
    assert report.invariants.get("no-fight") is True, summary
    assert report.invariants.get("visible-focus") is True, summary
    assert report.invariants.get("no-trap") is True, f"trap findings: {report.findings}"
    assert report.invariants.get("reachability") is True, f"unreached controls: {report.unreached}"
    assert report.unreached == [], f"unreached controls: {report.unreached}"

    bad = [finding for finding in report.findings if finding[0] in FORBIDDEN_FINDINGS]
    assert not bad, f"navigation findings: {bad}"
    unexpected = [finding for finding in report.findings if finding[0] != "disabled"]
    assert not unexpected, f"unexpected findings: {unexpected}"
    found_disabled = {finding[1] for finding in report.findings if finding[0] == "disabled"}
    assert found_disabled == set(disabled), (
        f"visible-but-disabled controls changed: expected {sorted(disabled)}, found {sorted(found_disabled)}")

    assert report.reached >= min_controls, summary
    moved = sum(count for outcome, count in report.outcomes.items() if outcome.startswith("moved-"))
    assert moved >= min_moved, (
        f"walk moved {moved} edges, floor {min_moved} (an empty page must not pass): {summary}")
    assert report.steps >= 6 * report.reached, summary


# --- per-page walks ----------------------------------------------------------------------------


def test_home_page_real_key_walk(qapp, nav_cleanup):
    _builder, root, _section = _home(qapp, nav_cleanup)
    _entry, report = _walk(qapp, root)
    _check_report(report, min_controls=8, min_moved=20)


def test_logs_page_console_is_the_single_terminal_row(qapp, nav_cleanup):
    """LogsPage's only row is the console pane, a terminal scroll member (NAVIGATION §2.3)."""
    builder, root, _section = _logs(qapp, nav_cleanup)
    # NavProbe.entry_of skips scroll panes by contract; the page's real entry row control is the pane.
    assert nav_flat_widgets(nav_owning_rows(root)) == [builder.renderOutput]
    entry, report = _walk(qapp, root, entry=builder.renderOutput)
    assert entry is builder.renderOutput
    # A standalone root has no neighbour to move to; assert the exact single surface instead of a move floor.
    assert report.total == 1 and report.reached == 1 and report.declared_visible == 1, report.summary()
    _check_report(report, min_controls=1, min_moved=0)
    assert report.steps == 6, report.summary()


def test_settings_page_real_key_walk(qapp, nav_cleanup):
    _builder, root, _section = _settings(qapp, nav_cleanup)
    _entry, report = _walk(qapp, root)
    _check_report(report, disabled=SETTINGS_DISABLED, min_controls=10, min_moved=30)


def test_download_page_real_key_walk(qapp, nav_cleanup):
    _builder, root, _section = _download(qapp, nav_cleanup)
    _entry, report = _walk(qapp, root)
    _check_report(report, min_controls=8, min_moved=25)


def test_advanced_settings_page_real_key_walk(qapp, nav_cleanup):
    _builder, root, _section = _advanced(qapp, nav_cleanup)
    _entry, report = _walk(qapp, root)
    _check_report(report, min_controls=5, min_moved=15)


def test_advanced_settings_rows_follow_visual_bands(qapp, nav_cleanup):
    """Each vertically stacked row is its own Up/Down row; the GPU yield combo is not merged with the checkbox row."""
    from sli_ui_toolkit.managers import focus_reason

    builder, root, _section = _advanced(qapp, nav_cleanup)
    # The shipped window starts with the Tiling checkbox off and hides its size row (ProcessTab.onTilingSwitch).
    builder.tileSizeContainer.setVisible(False)
    _settle(qapp, 8)

    def press(widget, key):
        widget.setFocus(focus_reason())
        _settle(qapp, 4)
        assert QApplication.focusWidget() is widget, f"could not focus {widget.objectName()}"
        QTest.keyClick(QApplication.focusWidget(), key)
        _settle(qapp, 6)
        return QApplication.focusWidget()

    assert press(builder.benchmarkModeCheckBox, Qt.Key.Key_Down) is builder.gpuYieldComboBox
    assert press(builder.gpuYieldComboBox, Qt.Key.Key_Down) is builder.tilingCheckBox
    assert press(builder.tilingCheckBox, Qt.Key.Key_Down) is builder.dynamicScaledOpticalFlowCheckBox
    assert press(builder.dynamicScaledOpticalFlowCheckBox, Qt.Key.Key_Down) is builder.ensembleCheckBox
    assert press(builder.ensembleCheckBox, Qt.Key.Key_Up) is builder.dynamicScaledOpticalFlowCheckBox
    assert press(builder.dynamicScaledOpticalFlowCheckBox, Qt.Key.Key_Up) is builder.tilingCheckBox
    assert press(builder.tilingCheckBox, Qt.Key.Key_Up) is builder.gpuYieldComboBox
    assert press(builder.gpuYieldComboBox, Qt.Key.Key_Up) is builder.benchmarkModeCheckBox
    assert press(builder.dynamicScaledOpticalFlowCheckBox, Qt.Key.Key_Right) is (
        builder.dynamicScaledOpticalFlowCheckBox
    ), "a single-control visual row must consume Right, not treat the next vertical row as its neighbour"

    builder.tilingCheckBox.setChecked(True)
    builder.tileSizeContainer.setVisible(True)
    _settle(qapp, 8)
    assert builder.tileSizeComboBox.isVisible(), "enabling tiling must reveal the tile-size row"
    assert press(builder.tilingCheckBox, Qt.Key.Key_Down) is builder.tileSizeComboBox
    assert press(builder.tileSizeComboBox, Qt.Key.Key_Up) is builder.tilingCheckBox
    assert press(builder.tileSizeComboBox, Qt.Key.Key_Down) is builder.dynamicScaledOpticalFlowCheckBox


def test_encoder_options_page_real_key_walk(qapp, nav_cleanup):
    _builder, root, _section = _encoder(qapp, nav_cleanup)
    _entry, report = _walk(qapp, root)
    _check_report(report, min_controls=7, min_moved=18)


def test_render_queue_tab_real_key_walk(qapp, nav_cleanup):
    """Standalone page: the queue table is its only row slot; its exit is host-provided (see the process walk)."""
    _builder, root, _section = _queue(qapp, nav_cleanup)
    _entry, report = _walk(qapp, root)
    _check_report(report, min_controls=4, min_moved=12)


def test_process_page_real_key_walk(qapp, nav_cleanup):
    builder, root, _section = _proc(qapp, nav_cleanup)
    _entry, report = _walk(qapp, root, traps=_proc_traps(builder))
    _check_report(report, disabled=PROC_DISABLED, min_controls=18, min_moved=60)
    assert "pipeline-deck" in report.exits, report.exits
    assert "preview-column" in report.exits, report.exits


def test_process_queue_tab_walk_records_island_exit(qapp, nav_cleanup):
    builder, root, _section = _proc(qapp, nav_cleanup, tab_index=2)
    _entry, report = _walk(qapp, root, traps=_proc_traps(builder))
    _check_report(report, min_controls=10, min_moved=30)
    assert "render-queue" in report.exits, report.exits
    assert "preview-column" in report.exits, report.exits


def test_process_logs_tab_walk_records_console_exit(qapp, nav_cleanup):
    builder, root, _section = _proc(qapp, nav_cleanup, tab_index=3)
    traps = _proc_traps(builder)
    traps["logs-console"] = builder.logs_page.renderOutput
    _entry, report = _walk(qapp, root, traps=traps)
    _check_report(report, min_controls=8, min_moved=20)
    assert "logs-console" in report.exits, report.exits
    assert "preview-column" in report.exits, report.exits
