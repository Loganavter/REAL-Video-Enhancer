"""The dialog text contract: one size channel, one conversion owner, one appended line at a time.

Three findings of `inv-toolkit-text-contract-2026-12-01` (D8, D9, D10) lived in the same class family: a blanket
font pass erased a declared variant, a local regex duplicated the toolkit's HTML flattening (and lost entities), and
the live output popup rebuilt its whole console on every worker line. All three are visible to a user reading a
dialog, and all three are pinned here.

Everything is offscreen; no worker thread is started (``blocking=False``).
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

from PySide6.QtGui import QFontInfo  # noqa: E402

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")


@pytest.fixture()
def factor_one():
    from sli_ui_toolkit.managers import UiScale

    scale = UiScale.get_instance()
    before = scale.factor()
    scale.set_factor(1.0)
    try:
        yield
    finally:
        scale.set_factor(before)


def test_a_declared_title_variant_survives_the_dialog_font_pass(qapp, factor_one):
    from sli_ui_toolkit.widgets import Text

    from src.ui.dialogs.toolkit_dialogs import SettingUpBackendPopup

    dialog = SettingUpBackendPopup(command=[], title="A title", blocking=False)
    try:
        dialog.show()
        qapp.processEvents()
        titles = [label for label in dialog.findChildren(Text) if label.text() == "A title"]
        assert len(titles) == 1
        title = titles[0]
        assert title.variant() == "group-title"
        # 13 design px, bold - NOT the 16 px body size the blanket pass used to pin.
        assert QFontInfo(title.font()).pixelSize() == 13
        assert title.font().bold()
    finally:
        dialog.close()


def test_the_console_uses_one_html_conversion_owner(qapp):
    from src.ui.dialogs.toolkit_dialogs import ConsoleSurface

    console = ConsoleSurface()
    console.setHtml("<p>A &amp; B</p><p>Second</p>")
    assert console.toPlainText() == "A & B\nSecond", "a local regex strip loses entities the toolkit resolves"


def test_progress_appends_one_line_instead_of_rebuilding_the_console(qapp):
    from src.ui.dialogs.toolkit_dialogs import DisplayCommandOutputPopup

    popup = DisplayCommandOutputPopup(command="", blocking=False)
    try:
        popup.setProgress("line one")
        popup.setProgress("line two")
        assert popup.totalCommandOutput == "line one\nline two\n"
        assert popup.plainTextEdit.toPlainText() == "line one\nline two"
    finally:
        popup.close()


def test_pip_raw_progress_line_drives_the_bar_without_entering_the_console(qapp):
    from src.ui.dialogs.toolkit_dialogs import DisplayCommandOutputPopup

    popup = DisplayCommandOutputPopup(command="", blocking=False)
    try:
        popup.setProgress("Progress 25 of 100")
        assert popup.progressBar.value() == 25
        assert popup.plainTextEdit.toPlainText() == "", "raw progress lines are bar telemetry, not console noise"
        assert "25%" in popup.statusLabel.text()
        popup.setProgress("Progress 80 of 100")
        assert popup.progressBar.value() == 80
        popup.setProgress("Installing collected packages: torch")
        assert popup.progressBar.value() == 0, "installation is not still 100% downloading"
        assert "Installing packages" in popup.statusLabel.text()
        popup.setProgress("line after")
        assert "Installing collected packages: torch" in popup.plainTextEdit.toPlainText()
    finally:
        popup.close()


def test_file_download_progress_is_not_shifted_by_ten_percent(qapp):
    from src.ui.dialogs.toolkit_dialogs import DownloadProgressPopup

    popup = DownloadProgressPopup(link="https://example.invalid/x", downloadLocation="/tmp/unused",
                                  title="Downloading X", blocking=False)
    try:
        popup.setProgress(50)
        assert popup.value() == 50
        assert "50%" in popup.label.text()
    finally:
        popup.close()


def test_setup_download_popup_builds_one_window_for_all_jobs(qapp):
    from src.ui.dialogs.toolkit_dialogs import SetupDownloadPopup

    jobs = [
        ("Downloading Python 3.12.9", "https://example.invalid/py", "/tmp/py", None),
        ("Downloading FFProbe", "https://example.invalid/probe", "/tmp/probe", None),
    ]
    popup = SetupDownloadPopup(jobs, blocking=False)
    try:
        assert popup.jobs == jobs
        assert popup.step_label.text() == "Preparing downloads..."
        assert popup.progressBar.maximum() == 100
    finally:
        popup.close()


def test_display_popup_reports_the_last_error_line(qapp):
    from src.ui.dialogs.toolkit_dialogs import DisplayCommandOutputPopup

    popup = DisplayCommandOutputPopup(command="", blocking=False)
    try:
        popup.setProgress("line one")
        popup.setProgress("ERROR: THESE PACKAGES DO NOT MATCH THE HASHES")
        popup.setProgress("more detail")
        assert popup.failure_summary() == "ERROR: THESE PACKAGES DO NOT MATCH THE HASHES"
    finally:
        popup.close()


def test_runtime_progress_uses_the_toolkit_dialog_with_structured_stages(qapp):
    from types import SimpleNamespace

    from src.runtime.runner import RuntimeEvent, STAGE_DONE, STAGE_DOWNLOADING, STAGE_PREPARING
    from src.ui.dialogs.toolkit_dialogs import DisplayCommandOutputPopup
    from src.ui.tabs.DownloadTab import DownloadTab

    tab = object.__new__(DownloadTab)
    tab.manager = SimpleNamespace(cancel=lambda: None)
    tab.progress_popup_factory = None
    tab.skip_progress_popup = False
    popup = tab._create_progress_popup("Installing runtime")
    try:
        assert isinstance(popup, DisplayCommandOutputPopup)
        assert popup.title == "Installing runtime"
        tab._update_progress_popup(popup, RuntimeEvent(STAGE_PREPARING, "raw internal text", 0, 0))
        assert popup.statusLabel.text() == "Preparing runtime"
        assert popup.plainTextEdit.toPlainText() == "Preparing runtime"
        tab._update_progress_popup(
            popup, RuntimeEvent(STAGE_DOWNLOADING, "Progress 500 of 1000", 500_000_000, 1_000_000_000)
        )
        assert popup.progressBar.value() == 50
        assert "50%" in popup.statusLabel.text()
        assert "500.0 MB / 1.0 GB" in popup.statusLabel.text()
        assert "Progress 500 of 1000" not in popup.plainTextEdit.toPlainText()
        tab._update_progress_popup(popup, RuntimeEvent(STAGE_DONE, "raw done", 1_000_000_000, 1_000_000_000))
        assert popup.progressBar.value() == 100
        assert popup.statusLabel.text() == "Runtime ready"
    finally:
        tab._close_progress_popup(popup)
