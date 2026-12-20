"""Selecting a file must not freeze the window, and must not start the backend twice.

Measured 2026-12-08 on this box: one selection ran `VideoLoader` on the GUI thread (a whole `rve-backend.py`
interpreter, ~0.35 s) **and then a second one** from the settings tab, which probed the same path again for its colour
tags. The first selection froze the window for 1.2 s, the next for 0.6 s - before any inference, before the queue,
with nothing on screen to say why.

Two facts are pinned here. The probe runs on its own thread and hands back the loader (which is what the window and
the tab already read). And the tab does not start a second backend for a path the window is reading or has read - the
duplicate is invisible on screen, which is why it survived this long.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")

from PySide6.QtTest import QSignalSpy  # noqa: E402
from PySide6.QtWidgets import QApplication, QLineEdit  # noqa: E402

from src.ui.files import input_probe


class _FakeLoader:
    """The attributes `MainWindow._inputProbed` and `SettingsTab.updateFFMpegCommand` read, nothing else."""

    def __init__(self, path: str, *, valid: bool = True) -> None:
        self.inputFile = path
        self._valid = valid
        self.color_space = "bt709"
        self.color_primaries = "bt709"
        self.color_transfer = "bt709"
        self.pixel_format = "yuv420p10le"
        self.is_hdr = True
        self.bit_depth = 10

    def loadVideo(self) -> None:
        pass

    def isValidVideo(self) -> bool:
        return self._valid

    def getData(self) -> None:
        pass


def _drain(app, thread, spy, timeout_ms: int = 5000) -> None:
    spy.wait(timeout_ms)
    thread.wait(timeout_ms)
    app.processEvents()


def test_a_valid_file_is_probed_once_and_the_loader_comes_back(qapp, monkeypatch):
    seen: list[str] = []

    def fake_loader(path):
        seen.append(path)
        return _FakeLoader(path)

    monkeypatch.setattr("src.media.VideoInfo.VideoLoader", fake_loader)
    thread = input_probe.InputProbeThread("/fixed/clip.mkv")
    spy = QSignalSpy(thread.probed)
    thread.start()
    _drain(qapp, thread, spy)

    assert seen == ["/fixed/clip.mkv"], "the probe ran more than once (or not at all)"
    assert spy.count() == 1
    loader = spy.at(0)[0]
    assert isinstance(loader, _FakeLoader), "the finished signal must carry the loader, not a summary"
    assert loader.color_primaries == "bt709"


def test_an_invalid_file_answers_none(qapp, monkeypatch):
    monkeypatch.setattr("src.media.VideoInfo.VideoLoader", lambda path: _FakeLoader(path, valid=False))
    thread = input_probe.InputProbeThread("/fixed/still.png")
    spy = QSignalSpy(thread.probed)
    thread.start()
    _drain(qapp, thread, spy)

    assert spy.count() == 1
    assert spy.at(0)[0] is None


def test_a_backend_that_will_not_start_answers_none_instead_of_killing_the_thread(qapp, monkeypatch):
    class _Boom:
        def __init__(self, path):
            raise RuntimeError("the backend interpreter is missing")

    monkeypatch.setattr("src.media.VideoInfo.VideoLoader", _Boom)
    thread = input_probe.InputProbeThread("/fixed/clip.mkv")
    spy = QSignalSpy(thread.probed)
    thread.start()
    _drain(qapp, thread, spy)

    assert spy.count() == 1
    assert spy.at(0)[0] is None


# --- the tab must reuse the window's probe --------------------------------------------------------------------------

def _tab(parent, settings_values: dict):
    """The settings glue without its constructor: only what `updateFFMpegCommand` reads."""
    from src.ui.tabs.SettingsTab import SettingsTab

    tab = SettingsTab.__new__(SettingsTab)
    tab.parent = parent
    tab.settings = types.SimpleNamespace(settings=dict(settings_values))
    command = QLineEdit()
    tab.page_handles = types.SimpleNamespace(
        general=types.SimpleNamespace(inputFileText=QLineEdit()),
        encoder=types.SimpleNamespace(EncoderCommand=command),
    )
    tab.encoder_command_user = False
    tab.input_file = None
    tab.in_pix_fmt = "yuv420p"
    tab.hdr_mode = False
    tab.color_space = None
    tab.color_primaries = None
    tab.color_transfer = None
    tab.out_pixel_fmt = "yuv420p"
    return tab


def _parent(*, probe=None, path=None, pending=None):
    written: list[str] = []
    page = types.SimpleNamespace(set_encoder_command=written.append)
    parent = types.SimpleNamespace(
        videoProbe=probe,
        videoProbePath=path,
        videoProbePending=pending,
        shell=types.SimpleNamespace(
            procPage_page=types.SimpleNamespace(generalSettingsPage=page, generalSettings_page=page)
        ),
        refreshed=0,
    )

    def update():
        parent.refreshed += 1

    parent.updateVideoGUIText = update
    parent.written = written
    return parent


SETTINGS = {"encoder": "libx265", "video_encoder_speed": "medium", "video_quality": "High",
            "video_pixel_format": "yuv420p", "auto_hdr_mode": "True", "encoder_command": ""}


def test_the_tab_reuses_the_probe_the_window_already_ran(qapp, monkeypatch):
    import src.ui.tabs.SettingsTab as settings_tab_module

    def forbidden(*_args, **_kwargs):
        raise AssertionError("the tab started a SECOND backend for a file the window already probed")

    monkeypatch.setattr(settings_tab_module, "VideoLoader", forbidden)
    loader = _FakeLoader("/fixed/clip.mkv")
    parent = _parent(probe=loader, path="/fixed/clip.mkv")
    tab = _tab(parent, SETTINGS)
    tab.page_handles.general.inputFileText.setText("/fixed/clip.mkv")

    tab.updateFFMpegCommand()

    assert tab.in_pix_fmt == "yuv420p10le", "the colour/pixel facts did not come from the window's probe"
    assert tab.color_primaries == "bt709"
    assert parent.refreshed == 1
    assert tab.page_handles.encoder.EncoderCommand.text().startswith("-c:v libx265")


def test_while_the_window_is_reading_the_file_the_tab_starts_nothing(qapp, monkeypatch):
    import src.ui.tabs.SettingsTab as settings_tab_module

    def forbidden(*_args, **_kwargs):
        raise AssertionError("the tab probed a path the window is still reading")

    monkeypatch.setattr(settings_tab_module, "VideoLoader", forbidden)
    parent = _parent(pending="/fixed/clip.mkv")
    tab = _tab(parent, SETTINGS)
    tab.page_handles.general.inputFileText.setText("/fixed/clip.mkv")
    tab.page_handles.encoder.EncoderCommand.setText("the command that was already there")

    tab.updateFFMpegCommand()

    assert tab.page_handles.encoder.EncoderCommand.text() == "the command that was already there", (
        "the command was rewritten from stale values while the probe was in flight")


def test_a_path_the_window_never_probed_still_uses_the_tab_own_probe(qapp, monkeypatch):
    """A URL typed by hand, or a tab without a window: the old path must keep working."""
    import src.ui.tabs.SettingsTab as settings_tab_module

    calls: list[str] = []

    def loader(path):
        calls.append(path)
        return _FakeLoader(path)

    monkeypatch.setattr(settings_tab_module, "VideoLoader", loader)
    monkeypatch.setattr(settings_tab_module, "is_probeable_input", lambda _path: True)
    parent = _parent()
    tab = _tab(parent, SETTINGS)
    tab.page_handles.general.inputFileText.setText("clip.mkv")

    tab.updateFFMpegCommand()

    assert calls == ["clip.mkv"]
    assert tab.color_space == "bt709"
