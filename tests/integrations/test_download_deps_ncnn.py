"""NCNN install stays out of the headless OpenCV's way; uninstall never removes shared numpy."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = str(Path(__file__).resolve().parents[2])
# App and backend are both `src` namespace packages; conftest puts backend first, so the app root goes
# first for this module (the house pattern in tests/layout/test_transport_row_plate.py).
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

from src.integrations import DownloadDeps  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH


class FakePopup:
    calls: list[tuple[str, list, object]] = []
    return_codes: list[int] = []

    def __init__(self, command, title="Running Command", progressBarLength=None, **_kwargs):
        self.command = list(command) if isinstance(command, (list, tuple)) else command
        type(self).calls.append((title, self.command, progressBarLength))

    def get_return_code(self):
        return type(self).return_codes.pop(0) if type(self).return_codes else 0


@pytest.fixture()
def deps(monkeypatch):
    FakePopup.calls = []
    FakePopup.return_codes = []
    monkeypatch.setattr(DownloadDeps, "DisplayCommandOutputPopup", FakePopup)
    monkeypatch.setattr(DownloadDeps, "log", lambda *args: None)
    monkeypatch.setattr(DownloadDeps, "PYTHON_EXECUTABLE_PATH", "/opt/rve/python/bin/python3")
    monkeypatch.setattr(DownloadDeps, "CWD", "/opt/rve")
    monkeypatch.setattr(DownloadDeps, "TEMP_DOWNLOAD_PATH", "/opt/rve/temp")
    monkeypatch.setattr(DownloadDeps, "IS_STEAM", False)
    monkeypatch.setattr(DownloadDeps, "PLATFORM", "linux")
    monkeypatch.delenv("TMPDIR", raising=False)
    return DownloadDeps.DownloadDependencies()


def _commands():
    return [command for _title, command, _total in FakePopup.calls]


def test_ncnn_install_uses_no_deps_so_opencv_python_cannot_replace_headless(deps):
    assert deps.downloadPythonDeps("ncnn", "2.9.0", "0.24.0", "+cu130", True) == 0

    commands = _commands()
    assert len(commands) == 1
    command = commands[0]
    assert "install" in command
    assert "--no-deps" in command
    for package in (
        "rife-ncnn-vulkan-python-tntwise==1.4.5",
        "upscale_ncnn_py==1.2.0",
        "ncnn==1.0.20250916",
        "numpy==2.2.2",
        "opencv-python-headless==4.11.0.86",
    ):
        assert package in command
    assert not any(item.startswith("opencv-python==") for item in command)


def test_ncnn_uninstall_leaves_shared_platform_dependencies(deps):
    assert deps.downloadPythonDeps("ncnn", "2.9.0", "0.24.0", "+cu130", False) == 0

    commands = _commands()
    assert len(commands) == 1
    command = commands[0]
    assert "uninstall" in command
    assert "rife-ncnn-vulkan-python-tntwise==1.4.5" in command
    assert "upscale_ncnn_py==1.2.0" in command
    assert "ncnn==1.0.20250916" in command
    for shared in ("numpy==2.2.2", "opencv-python-headless==4.11.0.86", "pillow==11.1.0"):
        assert shared not in command
