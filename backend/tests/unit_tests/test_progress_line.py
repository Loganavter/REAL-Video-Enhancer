import io
import logging
import os
import sys

import pytest


BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if BACKEND_DIR not in sys.path:
	sys.path.insert(0, BACKEND_DIR)

PROGRESS = "FPS: 29 Current Frame: 120 ETA: 0:03:19"


@pytest.fixture()
def util():
	module = pytest.importorskip("backend.rve_backend.utils.util")
	yield module
	module.set_inplace_line(False)


def _emit(util, message):
	"""Send a record through the installed handler's filter and formatting."""
	record = logging.LogRecord("RVE", logging.WARNING, __file__, 1, message, None, None)
	handler = logging.StreamHandler(io.StringIO())
	handler.addFilter(util._EndInplaceLineFilter())
	handler.handle(record)
	return handler.stream.getvalue()


def _redirect(monkeypatch):
	# inside the test body: pytest re-installs its own capture during fixture setup
	out, err = io.StringIO(), io.StringIO()
	monkeypatch.setattr(sys, "stdout", out)
	monkeypatch.setattr(sys, "stderr", err)
	return out, err


def test_the_fps_clock_starts_when_rendering_begins(monkeypatch):
    """The progress clock starts after preparation, not when the writer object was built.

    The renderer's timer used to start with the writer, ~15 s before frame rendering, and 1 frame / elapsed made
    FPS fall to 0.1 and then ramp linearly back to 35. The clock now starts at `begin_rendering`: first second
    reports 0, then frames / (now - render start).
    """
    import backend.rve_backend.ffmpeg as ffmpeg_module

    now = {"t": 100.0}
    monkeypatch.setattr(ffmpeg_module.time, "monotonic", lambda: now["t"])
    info = ffmpeg_module.InformationWriteOut(None, 1920, 1080, 100)

    now["t"] = 115.0                         # 15 s of engine init/probe readers/pre-scan after construction
    assert info.fps_rate(35) == 0.0, "nothing may be timed before rendering begins"
    assert info.remaining_seconds(35) == -1.0, "and no ETA can be invented before rendering begins"

    info.begin_rendering()
    now["t"] = 115.5
    info.setFramesRendered(17)
    assert info.fps_rate(17) == 0.0, "the first second reports 0"
    now["t"] = 116.0
    assert info.fps_rate(35) == 0.0, "the threshold is strictly elapsed > 1"
    now["t"] = 116.2
    assert info.fps_rate(35) == pytest.approx(35 / 1.2), "after 1 s: frames / (now - render start)"
    assert info.remaining_seconds(35) == pytest.approx((100 - 35) * 1.2 / 35)


def test_the_progress_line_stays_silent_until_rendering_and_uses_the_render_rate(monkeypatch):
    import backend.rve_backend.ffmpeg as ffmpeg_module

    now = {"t": 20.0}
    monkeypatch.setattr(ffmpeg_module.time, "monotonic", lambda: now["t"])
    info = ffmpeg_module.InformationWriteOut(None, 1920, 1080, 100)
    printed: list[str] = []
    monkeypatch.setattr(info, "realTimePrint", printed.append)

    def stop_after_sleep(_seconds):
        info.stopWriting()

    monkeypatch.setattr(ffmpeg_module.time, "sleep", stop_after_sleep)

    now["t"] = 35.0
    info.setFramesRendered(50)
    info.writeOutInformation()                   # pre-scan/preparation: nothing printed
    assert printed == []

    info.begin_rendering()
    info.stop = False
    now["t"] = 36.5
    info.setFramesRendered(60)
    info.writeOutInformation()
    assert printed == ["FPS: 40.0 Current Frame: 60 ETA: 0:00:01"]


def test_a_warning_never_lands_on_the_progress_line(util, monkeypatch):
	out, _ = _redirect(monkeypatch)
	util.set_inplace_line(True)
	sys.stdout.write("\r" + PROGRESS)

	assert _emit(util, "host timeline: upload 0.12") == "host timeline: upload 0.12\n"
	# the record ended the in-place line: the front end reads "ETA: 0:03:19" as one whole line
	assert out.getvalue() == "\r" + PROGRESS + "\n"


def test_the_installed_rve_handler_is_line_aware(util):
	logger = logging.getLogger("RVE")
	aware = [h for h in logger.handlers if getattr(h, "_rve_inplace_aware", False)]
	assert len(aware) == 1
	assert any(isinstance(f, util._EndInplaceLineFilter) for f in aware[0].filters)
	assert logger.propagate is False


def test_log_ends_the_progress_line(util, monkeypatch):
	out, err = _redirect(monkeypatch)
	util.set_inplace_line(True)
	out.write("\r" + PROGRESS)

	util.log("something")

	assert out.getvalue() == "\r" + PROGRESS + "\n"
	assert err.getvalue() == "BACKEND: something\n"


def test_nothing_is_written_when_no_line_is_open(util, monkeypatch):
	out, _ = _redirect(monkeypatch)
	util.set_inplace_line(False)
	_emit(util, "int8: start")
	util.log("plain")
	assert out.getvalue() == ""
