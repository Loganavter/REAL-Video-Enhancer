"""The backend's GPU report is a COUNT, and each count gets an honest control.

User report, 2026-11-26: the "NCNN GPU ID" and "PyTorch GPU ID" steppers looked dead while "Upscale Scale" right
below worked. On a one-GPU machine (`PyTorch GPU 0: NVIDIA GeForce RTX 4060 Ti`) the report read 0 - the counter
started at -1 and clamped - so the field's range was `0..0`: nothing to step. NCNN prints no device line (the
backend was pytorch) and `max(0, -1)` was ALSO 0, so "no GPU of this backend" and "the only GPU" were the same
number.

The contract this file pins:

* `parse_backend_report` counts DEVICE LINES from 0: 0, 1 and 3 `PyTorch GPU n` lines are 0, 1 and 3 devices;
* the Render Settings page turns each count into the honest control - `0` disables the whole row and says which
  backend reported nothing, `1` disables the stepper at the only id, `2+` gives it the live range `0 .. count - 1`;
* the glue hands COUNTS to the page and never a maximum to a widget, so the page's own rows stay the page's.

Runs offscreen only. The two rows on a real one-GPU window (disabled with a readable reason, not an inert stepper)
are `LIVE-PROOF WANTED` in `DONE.md`.
"""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from src.ui.pages.render_settings import RenderSettingsPage  # noqa: E402
from src.app import startup  # noqa: E402

#: The two rows as the page builds them: (label attribute, stepper attribute, the backend name the reason names).
ROWS = (
    ("label_45", "ncnn_gpu_id", "NCNN"),
    ("label_43", "pytorch_gpu_id", "PyTorch"),
)


# --- 1. the report is a count ----------------------------------------------------------------------


@pytest.mark.parametrize("devices", [0, 1, 3])
def test_the_report_counts_device_lines_from_zero(devices):
    """One line per device: N `PyTorch GPU n` lines are N devices, never N-1 (one line used to read as zero)."""
    text = "".join(f"PyTorch GPU {index}: GPU {index}\n" for index in range(devices))
    report = startup.parse_backend_report(text)
    assert report.pytorch_gpu_count == devices
    assert report.ncnn_gpu_count == 0
    assert report.half_precision is False


def test_a_device_named_line_counts_once():
    """The probe prints `PyTorch GPU 0: <name>`; the name is not a second line and the id is not a count."""
    report = startup.parse_backend_report(
        "PyTorch GPU 0: NVIDIA GeForce RTX 4060 Ti\n"
        "PyTorch GPU 1: NVIDIA GeForce RTX 3060\n"
        "Half precision support: True\n"
    )
    assert report.pytorch_gpu_count == 2
    assert report.half_precision is True


# --- 2. a count of zero disables the row, and says why ---------------------------------------------


@pytest.fixture()
def page(qapp):
    """A real Render Settings tab, shown at factor 1.0 offscreen (`test_general_settings_info.py`'s recipe)."""
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from sli_ui_toolkit.managers import UiScale

    UiScale.get_instance().set_factor(1.0)
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    tab = RenderSettingsPage()
    root = tab.build()
    root.resize(900, 700)
    root.show()
    for _ in range(8):
        qapp.processEvents()
    tab._test_root = root  # keep the root alive for the duration of the test
    return tab


def test_no_devices_disables_the_whole_row_and_names_the_backend(page):
    page.apply_gpu_counts(ncnn_gpu_count=0, pytorch_gpu_count=0)
    for label_name, stepper_name, backend in ROWS:
        label = getattr(page, label_name)
        stepper = getattr(page, stepper_name)
        assert not label.isEnabled(), f"{backend}: the label of an empty row must read as unavailable"
        assert not stepper.isEnabled(), f"{backend}: no device means no stepper to move"
        assert stepper.maximum() == 0
        assert "reports no GPU" in stepper.toolTip()
        assert backend in stepper.toolTip(), f"the reason must name {backend}"


def test_one_device_forces_the_only_id_and_disables_the_stepper(page):
    page.apply_gpu_counts(ncnn_gpu_count=1, pytorch_gpu_count=1)
    for label_name, stepper_name, backend in ROWS:
        label = getattr(page, label_name)
        stepper = getattr(page, stepper_name)
        assert label.isEnabled(), f"{backend}: one device is a real choice of row, just not of id"
        assert not stepper.isEnabled(), f"{backend}: there is nothing to choose with one device"
        assert stepper.maximum() == 0
        assert stepper.value() == 0
        assert stepper.text() == "0", "a fixed value, not a dead arrow"
        assert "one GPU" in stepper.toolTip()
        assert backend in stepper.toolTip()


def test_two_or_more_devices_step_over_zero_to_count_minus_one(page):
    page.apply_gpu_counts(ncnn_gpu_count=3, pytorch_gpu_count=2)
    expected = (("label_45", "ncnn_gpu_id", "NCNN", 2), ("label_43", "pytorch_gpu_id", "PyTorch", 1))
    for label_name, stepper_name, backend, maximum in expected:
        label = getattr(page, label_name)
        stepper = getattr(page, stepper_name)
        assert label.isEnabled()
        assert stepper.isEnabled(), f"{backend}: {maximum + 1} devices are a live range 0..{maximum}"
        assert stepper.maximum() == maximum
        assert stepper.value() == 0
        stepper.setValue(maximum)
        assert stepper.value() == maximum
        assert stepper.text() == str(maximum)


# --- 3. the stored value stays readable, and a stale one cannot survive ------------------------------


def test_a_stale_stored_id_is_clamped_not_shown_on_a_disabled_stepper(page):
    """The restore path (`SettingsTab.connectSettingText`) calls `setValue` on whatever the file held."""
    page.apply_gpu_counts(ncnn_gpu_count=1, pytorch_gpu_count=1)
    page.pytorch_gpu_id.setValue(4)
    assert page.pytorch_gpu_id.value() == 0
    assert page.pytorch_gpu_id.text() == "0"
    assert isinstance(page.pytorch_gpu_id.text(), str), "the setting key keeps its string/int shape"


def test_re_applying_a_count_keeps_its_statement(page):
    """A settings reset re-reads the values but not the probe; the range must not drift back to the default 0..100."""
    page.apply_gpu_counts(ncnn_gpu_count=4, pytorch_gpu_count=1)
    assert page.ncnn_gpu_id.maximum() == 3
    assert page.pytorch_gpu_id.maximum() == 0
    assert not page.pytorch_gpu_id.isEnabled()


# --- 4. the glue passes counts, the page owns the widgets -------------------------------------------


def test_the_glue_hands_the_page_counts_and_never_a_maximum_to_a_stepper():
    source = Path(__file__).resolve().parents[2] / "src" / "ui" / "tabs" / "SettingsTab.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    called = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == "apply_gpu_counts"
    ]
    assert called, "SettingsTab no longer states the GPU rows' controls from the probe's counts"
    assert {keyword.arg for keyword in called[0].keywords} == {"ncnn_gpu_count", "pytorch_gpu_count"}
    offenders = [
        node.lineno for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == "setMaximum"
    ]
    assert not offenders, (
        "SettingsTab sets a widget's maximum again (line(s) "
        + ", ".join(str(line) for line in offenders)
        + "): the Render Settings page owns its rows"
    )


# --- 5. the Backends summary names the actual GPU model ---------------------------------------------------


def _summary_with_gpu_names(gpu_names=(), gpu_vendors=("nvidia",), cc=(8, 9)):
    from src.ui.pages.download_page import RuntimeSummary

    return RuntimeSummary(
        backend="pytorch",
        gpu_vendors=tuple(gpu_vendors),
        compute_capability=cc,
        driver_version="580.65.06",
        channel_id="pytorch-cuda-cu132",
        channel_label="PyTorch 2.15.0 CUDA 13.2",
        required_bytes=123,
        installed=False,
        reason="selected",
        gpu_names=tuple(gpu_names),
    )


def test_runtime_summary_renders_the_real_gpu_model_and_keeps_vendor_and_cc():
    from src.ui.text import i18n
    from src.ui.pages.download_page import render_runtime_summary

    previous = i18n.current_language()
    i18n.configure_i18n("en")
    try:
        text = render_runtime_summary(
            _summary_with_gpu_names(gpu_names=("NVIDIA GeForce RTX 4060 Ti",))
        )
        assert "Detected GPU: NVIDIA GeForce RTX 4060 Ti (cc 8.9)" in text
        assert "NVIDIA" in text and "RTX 4060 Ti" in text

        # A model name without the vendor token still keeps the vendor in the line.
        no_vendor = render_runtime_summary(
            _summary_with_gpu_names(gpu_names=("GeForce RTX 4060 Ti",))
        )
        assert "NVIDIA" in no_vendor and "GeForce RTX 4060 Ti" in no_vendor

        # Several adapters are listed once each, in probe order.
        multi = render_runtime_summary(_summary_with_gpu_names(
            gpu_names=("NVIDIA GeForce RTX 4060 Ti", "Intel UHD Graphics 770", "NVIDIA GeForce RTX 4060 Ti"),
            gpu_vendors=("nvidia", "intel"),
        ))
        assert "NVIDIA GeForce RTX 4060 Ti, Intel UHD Graphics 770 (cc 8.9)" in multi
        assert multi.count("RTX 4060 Ti") == 1

        i18n.configure_i18n("ru")
        ru_text = render_runtime_summary(
            _summary_with_gpu_names(gpu_names=("NVIDIA GeForce RTX 4060 Ti",))
        )
        assert "Обнаруженный GPU: NVIDIA GeForce RTX 4060 Ti (cc 8.9)" in ru_text
    finally:
        i18n.configure_i18n(previous)


def test_runtime_summary_without_a_model_keeps_the_existing_vendor_only_line():
    from src.ui.text import i18n
    from src.ui.pages.download_page import render_runtime_summary

    previous = i18n.current_language()
    i18n.configure_i18n("en")
    try:
        text = render_runtime_summary(_summary_with_gpu_names(gpu_names=(), cc=(8, 6)))
        assert "Detected GPU: NVIDIA (cc 8.6)" in text
        none = render_runtime_summary(
            _summary_with_gpu_names(gpu_names=(), gpu_vendors=(), cc=None)
        )
        assert none.startswith("Detected GPU: none detected")
    finally:
        i18n.configure_i18n(previous)


def test_summarize_runtime_carries_probe_gpu_names_into_the_summary():
    from src.runtime.manifest import load_manifest
    from src.runtime.select import HostProbe
    from src.ui.pages.download_page import render_runtime_summary, summarize_runtime

    manifest = load_manifest(str(Path(__file__).resolve().parents[2] / "runtime" / "manifest.json"))
    probe = HostProbe(
        platform="linux",
        arch="x86_64",
        python_version="3.12.9",
        gpu_vendors=frozenset({"nvidia"}),
        compute_capability=(8, 9),
        driver_version="580.65.06",
        disk_free_bytes=20_000_000_000,
        gpu_names=("NVIDIA GeForce RTX 4060 Ti",),
    )
    summary = summarize_runtime(manifest, probe)
    assert summary.channel_id == "pytorch-cuda-cu132"
    assert summary.gpu_names == ("NVIDIA GeForce RTX 4060 Ti",)
    assert "NVIDIA GeForce RTX 4060 Ti (cc 8.9)" in render_runtime_summary(summary)


def _fake_probe_outputs(monkeypatch, module, table):
    """Route `subprocess.check_output` by the executable name for a deterministic hardware probe."""
    def fake(cmd, *args, **kwargs):
        name = cmd[0] if isinstance(cmd, (list, tuple)) else str(cmd).split()[0]
        if name in table:
            value = table[name]
            if isinstance(value, BaseException):
                raise value
            return value
        raise OSError(f"unexpected probe command: {cmd!r}")

    monkeypatch.setattr(module.subprocess, "check_output", fake)


def test_host_gpu_names_linux_parses_nvidia_smi_and_lspci_outputs(monkeypatch):
    import src.system.gpu_detect as GD

    monkeypatch.setattr(GD, "PLATFORM", "linux")
    _fake_probe_outputs(monkeypatch, GD, {
        "nvidia-smi": "NVIDIA GeForce RTX 4060 Ti\n",
        "lspci": (
            "01:00.0 VGA compatible controller: NVIDIA Corporation AD106 [GeForce RTX 4060 Ti] (rev a1)\n"
            "00:02.0 VGA compatible controller: Intel Corporation Raptor Lake-S GT1 [UHD Graphics 770] (rev 06)\n"
            "01:00.1 Audio device: NVIDIA Corporation AD106 High Definition Audio Controller (rev a1)\n"
        ),
    })
    assert GD.host_gpu_names() == ("NVIDIA GeForce RTX 4060 Ti", "Intel UHD Graphics 770")


def test_host_gpu_names_lspci_keeps_ti_and_non_rtx_cards(monkeypatch):
    import src.system.gpu_detect as GD

    monkeypatch.setattr(GD, "PLATFORM", "linux")
    _fake_probe_outputs(monkeypatch, GD, {
        "nvidia-smi": OSError("nvidia-smi missing"),
        "lspci": (
            "01:00.0 VGA compatible controller: NVIDIA Corporation GP104 [GeForce GTX 1080] (rev a1)\n"
            "02:00.0 VGA compatible controller: Advanced Micro Devices, Inc. [AMD/ATI] Navi 31 [Radeon RX 7900 XTX]\n"
        ),
    })
    assert GD.host_gpu_names() == ("NVIDIA GeForce GTX 1080", "AMD Radeon RX 7900 XTX")


def test_host_gpu_names_windows_registry_and_macos_system_profiler(monkeypatch):
    import src.system.gpu_detect as GD

    monkeypatch.setattr(GD, "PLATFORM", "win32")
    monkeypatch.setattr(GD, "_windows_registry_gpu_names", lambda: ["NVIDIA GeForce RTX 4060 Ti"])
    assert GD.host_gpu_names() == ("NVIDIA GeForce RTX 4060 Ti",)

    monkeypatch.setattr(GD, "PLATFORM", "darwin")
    _fake_probe_outputs(monkeypatch, GD, {
        "system_profiler": (
            "Graphics/Displays:\n"
            "    Apple M1 Pro:\n"
            "      Chipset Model: Apple M1 Pro\n"
            "      Type: GPU\n"
        ),
    })
    assert GD.host_gpu_names() == ("Apple M1 Pro",)

    monkeypatch.setattr(GD, "PLATFORM", "plan9")
    assert GD.host_gpu_names() == ()


def test_gpu_detect_model_uses_the_full_card_name_not_a_brittle_regex(monkeypatch):
    import src.system.gpu_detect as GD

    monkeypatch.setattr(GD, "log", lambda *_args, **_kwargs: None)
    detector = object.__new__(GD.GPUDetect)
    detector.gpu_info = (
        "01:00.0 VGA compatible controller: NVIDIA Corporation AD106 [GeForce RTX 4060 Ti] (rev a1)"
    )
    assert detector.getModelOfGPU() == "NVIDIA GeForce RTX 4060 Ti"
    detector.gpu_info = (
        "01:00.0 VGA compatible controller: NVIDIA Corporation GP104 [GeForce GTX 1080] (rev a1)"
    )
    assert detector.getModelOfGPU() == "NVIDIA GeForce GTX 1080"


def test_build_host_probe_and_download_tab_take_actual_gpu_names(monkeypatch):
    import types

    import src.system.gpu_detect as GD
    from src.ui.pages.download_page import build_host_probe
    from src.ui.tabs.DownloadTab import DownloadTab

    monkeypatch.setattr(GD, "host_gpu_names", lambda: ("NVIDIA GeForce RTX 4060 Ti",))
    monkeypatch.setattr(GD, "host_gpu_vendors", lambda: {"nvidia"})
    monkeypatch.setattr(GD, "compute_capability", lambda: (8, 9))
    probe = build_host_probe(
        platform="linux",
        arch="x86_64",
        python_version="3.12.9",
        driver_version="580.65.06",
        disk_free_bytes=10**12,
    )
    assert probe.gpu_names == ("NVIDIA GeForce RTX 4060 Ti",)

    tab = object.__new__(DownloadTab)
    tab.parent = types.SimpleNamespace(
        fullOutput="PyTorch GPU 0: NVIDIA GeForce RTX 4060 Ti\n"
    )
    tab._host_probe = None
    from_tab = tab._current_probe()
    assert from_tab.gpu_names == ("NVIDIA GeForce RTX 4060 Ti",)

    tab.parent = types.SimpleNamespace(fullOutput="")
    tab._host_probe = None
    fallback = tab._current_probe()
    assert fallback.gpu_names == ("NVIDIA GeForce RTX 4060 Ti",)
