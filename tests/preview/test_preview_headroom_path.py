"""Headroom for the preview frame path: coalesced telemetry flushes and zero-copy owned-plane uploads.

Offscreen and GPU-free. The frozen sibling suites (``test_preview_yuv.py``, ``test_overlay_compositing.py``,
``test_preview_controls.py`` and ``tests/telemetry/test_preview_telemetry.py``) remain the parity oracle for the frame
path. This file adds the headroom checks around them:

* telemetry keeps exact record text, escaping, ordering and observation-point visibility, while a burst of per-frame
  records pays fewer file ``flush()`` calls than records (deterministic, no wall-clock dependence);
* an owned immutable ``bytes`` plane - directly or through a full read-only contiguous ``memoryview`` over it - reaches
  ``QRhiTextureSubresourceUploadDescription`` with no second copy; partial, writable, cast or non-bytes buffers keep
  the existing byte-identical copy;
* YUV and RGBA frames keep their sizes, formats and geometry at the current DPR (run at DPR 1 and under
  ``QT_SCALE_FACTOR=2``).
"""

from __future__ import annotations

import os

import pytest

from src.preview.transport import telemetry


# -- telemetry: coalesced flushes, exact lines and order ---------------------------------------------


class _SpyHandle:
    """A file-handle stand-in that records writes and counts explicit ``flush()`` calls."""

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.flushes = 0

    @property
    def text(self) -> str:
        return "".join(self.parts)

    def write(self, payload: str) -> int:
        self.parts.append(str(payload))
        return len(str(payload))

    def flush(self) -> None:
        self.flushes += 1

    def close(self) -> None:
        pass


@pytest.fixture()
def spy_file(monkeypatch):
    """Route the real file writer to a spy handle with a clean counter/session state."""
    telemetry._reset(session=True)  # noqa: SLF001 - a clean window for a forced stats line
    monkeypatch.setenv(telemetry.ENV_NAME, "1")
    spy = _SpyHandle()
    monkeypatch.setattr(telemetry, "_writer", None)
    monkeypatch.setattr(telemetry, "_open_file", spy)
    monkeypatch.setattr(telemetry, "_opened_path", "spy")
    monkeypatch.setattr(telemetry, "_open_bytes", 0)
    monkeypatch.setattr(telemetry, "_pending_bytes", 0)
    monkeypatch.setattr(telemetry, "_pending_level", None)
    monkeypatch.setattr(telemetry, "_handle", lambda: spy)
    yield spy
    telemetry._reset(session=True)


def test_a_draw_burst_keeps_exact_order_and_flushes_fewer_times_than_records(spy_file):
    for i in range(5):
        telemetry.event("draw", mode="single", half="result", idx=i,
                        reason="queue-decode-failed: boom happened")
    assert spy_file.flushes == 0, "per-paint draw lines must ride the write buffer, not flush one per record"

    assert telemetry.maybe_stats(force=True) is True
    assert spy_file.flushes == 1, "the per-second aggregate is the observation point that flushes the burst"

    lines = spy_file.text.splitlines()
    assert len(lines) == 6
    for i in range(5):
        assert lines[i] == (
            f'preview: draw mode=single half=result idx={i} '
            'reason="queue-decode-failed: boom happened" record=delta')
        parsed = telemetry.parse(lines[i])
        assert parsed["_event"] == "draw" and parsed["idx"] == str(i)
        assert parsed["reason"] == "queue-decode-failed: boom happened"
        assert parsed["record"] == "delta"
    assert lines[-1].startswith("preview: stats frames=0 "), lines[-1]
    assert telemetry.parse(lines[-1])["_event"] == "stats"
    assert spy_file.flushes < len(lines), "coalescing must beat one flush per record"


def test_per_frame_arbitrate_lines_ride_the_buffer_until_the_stats_observation(spy_file):
    for i in range(3):
        assert telemetry.arbitrate(f"pane t={i / 60:.3f}", inputs={"band_s": 0.0}, candidates=(),
                                   winner="pane.paint", code="paint") is True
    assert spy_file.flushes == 0, "per-frame arbitrate records must not flush one syscall per frame"

    assert telemetry.maybe_stats(force=True) is True
    assert spy_file.flushes == 1, "the per-second aggregate is the observation point that flushes them"
    lines = spy_file.text.splitlines()
    assert sum(1 for line in lines if line.startswith("preview: arbitrate ")) == 3
    assert lines[-1].startswith("preview: stats ")
    assert spy_file.flushes < len(lines)


def test_an_action_record_flushes_pending_lines_first_in_exact_order(spy_file):
    telemetry.event("draw", mode="single", half="result", idx=1)
    telemetry.event("draw", mode="single", half="result", idx=2)
    assert spy_file.flushes == 0

    telemetry.event("hold on", playhead="1.500", reason='a "b" \\ c')
    assert spy_file.flushes == 1, "an action line is a documented observation point"

    lines = spy_file.text.splitlines()
    assert len(lines) == 3
    assert lines[0].endswith(" idx=1 record=delta")
    assert lines[1].endswith(" idx=2 record=delta")
    assert lines[2] == 'preview: hold on playhead=1.500 reason="a \\"b\\" \\\\ c"'


def test_explicit_flush_pushes_the_buffer_and_a_level_change_flushes_it_first(spy_file, monkeypatch):
    telemetry.event("draw", mode="single", half="result", idx=1)
    assert spy_file.flushes == 0
    telemetry.flush()
    assert spy_file.flushes == 1
    assert spy_file.text.splitlines()[-1].endswith(" idx=1 record=delta")

    # A verbosity change starts a new buffered window; the old window is flushed first so records never reorder.
    telemetry.event("draw", mode="single", half="result", idx=2)
    assert spy_file.flushes == 1
    monkeypatch.setenv(telemetry.ENV_NAME, "2")
    telemetry.event("draw", mode="single", half="result", idx=3)
    assert spy_file.flushes == 2, "a level change flushes the previous buffered records"
    assert spy_file.text.splitlines()[1].endswith(" idx=2 record=delta")
    assert spy_file.text.splitlines()[2].endswith(" idx=3 record=paint")


def test_the_write_buffer_is_bounded_by_bytes(spy_file, monkeypatch):
    monkeypatch.setattr(telemetry, "BUFFER_BYTES", 200)
    for i in range(10):
        telemetry.event("draw", mode="single", half="result", idx=i)
    assert 0 < spy_file.flushes < 10
    telemetry.flush()
    lines = spy_file.text.splitlines()
    assert len(lines) == 10
    assert [telemetry.parse(line)["idx"] for line in lines] == [str(i) for i in range(10)]


def test_a_real_file_shows_complete_lines_at_the_stats_observation_point(monkeypatch, tmp_path):
    path = tmp_path / "preview-headroom.log"
    monkeypatch.setenv(telemetry.FILE_ENV_NAME, str(path))
    monkeypatch.delenv(telemetry.ENV_NAME, raising=False)
    telemetry._reset(session=True)  # noqa: SLF001
    saved = (telemetry._writer, telemetry._open_file, telemetry._opened_path,  # noqa: SLF001
             telemetry._open_bytes, telemetry._pending_bytes, telemetry._pending_level)
    telemetry.set_writer(None)
    telemetry._open_file = None  # noqa: SLF001
    telemetry._opened_path = None  # noqa: SLF001
    telemetry._pending_bytes = 0  # noqa: SLF001
    telemetry._pending_level = None  # noqa: SLF001
    telemetry._session_paths.discard(str(path))  # noqa: SLF001
    try:
        telemetry.event("draw", mode="single", half="result", idx=0)
        telemetry.event("draw", mode="single", half="result", idx=1)
        telemetry.maybe_stats(force=True)
        lines = path.read_text(encoding="utf-8").splitlines()
    finally:
        telemetry.close()
        telemetry._session_paths.discard(str(path))  # noqa: SLF001
        (telemetry._writer, telemetry._open_file, telemetry._opened_path,  # noqa: SLF001
         telemetry._open_bytes, telemetry._pending_bytes, telemetry._pending_level) = saved

    assert lines[0].startswith("# preview telemetry session ")
    assert lines[1].startswith("preview: draw ") and " idx=0 " in lines[1]
    assert lines[2].startswith("preview: draw ") and " idx=1 " in lines[2]
    assert lines[3].startswith("preview: stats frames=0 "), lines[3]


# -- renderer: zero-copy owned planes, byte-identical copies for foreign buffers ----------------------


def _planes(width: int, height: int, fmt: str = "yuv420p10le", fill: int = 17):
    """Three tightly packed planes for a 4:2:0 picture, with the format's own byte strides."""
    chroma_w, chroma_h = (width + 1) // 2, (height + 1) // 2
    if fmt == "yuv420p":
        planes = (bytes([fill]) * (width * height),
                  bytes([fill]) * (chroma_w * chroma_h),
                  bytes([fill]) * (chroma_w * chroma_h))
        strides = (width, chroma_w, chroma_w)
    else:
        planes = (bytes([fill]) * (width * height * 2),
                  bytes([fill]) * (chroma_w * chroma_h * 2),
                  bytes([fill]) * (chroma_w * chroma_h * 2))
        strides = (width * 2, chroma_w * 2, chroma_w * 2)
    return planes, strides


def _capture_upload_api(monkeypatch):
    """Replace the QRhi upload-description types with recorders; returns the created descriptions."""
    pytest.importorskip("PySide6")
    from src.preview.widgets import preview_renderer as module

    captured = []

    class _Description:
        def __init__(self, data):
            self.data = data
            self.stride = None
            captured.append(self)

        def setDataStride(self, stride):  # noqa: N802 - QRhi spelling
            self.stride = int(stride)

    class _Entry:
        def __init__(self, _layer, _level, description):
            self._description = description

        def description(self):
            return self._description

    class _UploadDescription:
        def __init__(self, entry):
            self._entry = entry

        def entryAt(self, _index):  # noqa: N802 - QRhi spelling
            return self._entry

    monkeypatch.setattr(module, "QRhiTextureSubresourceUploadDescription", _Description)
    monkeypatch.setattr(module, "QRhiTextureUploadEntry", _Entry)
    monkeypatch.setattr(module, "QRhiTextureUploadDescription", _UploadDescription)
    return captured


class _Updates:
    def __init__(self) -> None:
        self.uploads: list[tuple[object, object]] = []

    def uploadTexture(self, texture, description) -> None:  # noqa: N802 - QRhi spelling
        self.uploads.append((texture, description))


def test_plane_upload_helper_is_zero_copy_only_for_owned_bytes_and_full_readonly_views():
    pytest.importorskip("PySide6")
    from src.preview.widgets.preview_renderer import _plane_upload_bytes

    data = bytes(range(64))
    assert _plane_upload_bytes(data) is data, "an owned bytes plane must be passed through unchanged"
    assert _plane_upload_bytes(memoryview(data)) is data, "a full read-only view unwraps to its backing bytes"
    assert _plane_upload_bytes(memoryview(data)[:]) is data
    assert _plane_upload_bytes(memoryview(memoryview(data))) is data

    for view in (memoryview(data)[:32], memoryview(data)[1:], memoryview(data)[::2],
                 memoryview(bytearray(data)), memoryview(bytearray(data))[:],
                 memoryview(data).cast("H")):
        payload = _plane_upload_bytes(view)
        assert type(payload) is bytes
        assert payload == bytes(view), "a foreign/writable/partial view must copy byte-identically"
        assert payload is not data
    assert _plane_upload_bytes(bytearray(data)) == data
    assert type(_plane_upload_bytes(bytearray(data))) is bytes


def test_upload_planes_hands_owned_bytes_and_full_views_to_rhi_without_a_second_copy(monkeypatch):
    pytest.importorskip("PySide6")
    from src.preview.widgets.preview_renderer import PreviewFrame, PreviewRenderer

    _capture_upload_api(monkeypatch)
    planes, strides = _planes(8, 8, "yuv420p10le", fill=21)
    textures = (object(), object(), object())
    frame = PreviewFrame(format="yuv420p10le", width=8, height=8, planes=planes, strides=strides)
    updates = _Updates()
    PreviewRenderer._upload_planes(updates, frame, textures)

    assert [texture for texture, _description in updates.uploads] == list(textures), "Y, U, V order is unchanged"
    payloads = [description.entryAt(0).description().data for _texture, description in updates.uploads]
    assert all(payloads[i] is planes[i] for i in range(3)), "owned bytes must not be copied"
    assert [description.entryAt(0).description().stride
            for _texture, description in updates.uploads] == list(strides)

    # The widget's set_frame_planes wraps bytes in memoryview: a full read-only view still unwraps to the bytes.
    views = tuple(memoryview(plane) for plane in planes)
    updates2 = _Updates()
    PreviewRenderer._upload_planes(
        updates2,
        PreviewFrame(format="yuv420p10le", width=8, height=8, planes=views, strides=strides),
        textures)
    payloads2 = [description.entryAt(0).description().data for _texture, description in updates2.uploads]
    assert all(payloads2[i] is planes[i] for i in range(3)), "a full read-only memoryview over bytes is zero-copy"


def test_upload_planes_still_copies_partial_writable_and_foreign_planes_byte_identically(monkeypatch):
    pytest.importorskip("PySide6")
    from src.preview.widgets.preview_renderer import PreviewFrame, PreviewRenderer

    _capture_upload_api(monkeypatch)
    planes, strides = _planes(8, 8, "yuv420p", fill=7)
    luma_partial = memoryview(planes[0])[:-1]
    chroma_writable = memoryview(bytearray(planes[1]))
    chroma_foreign = bytearray(planes[2])
    frame = PreviewFrame(format="yuv420p", width=8, height=8,
                         planes=(luma_partial, chroma_writable, chroma_foreign), strides=strides)
    updates = _Updates()
    PreviewRenderer._upload_planes(updates, frame, (object(), object(), object()))

    payloads = [description.entryAt(0).description().data for _texture, description in updates.uploads]
    assert all(type(payload) is bytes for payload in payloads)
    assert payloads[0] == bytes(luma_partial) and payloads[0] is not planes[0]
    assert payloads[1] == bytes(planes[1]) and payloads[1] is not planes[1]
    assert payloads[2] == bytes(planes[2]) and payloads[2] is not chroma_foreign
    assert [description.entryAt(0).description().stride
            for _texture, description in updates.uploads] == list(strides)


def test_rgba_frame_contract_and_pixel_budget_are_unchanged():
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSize
    from PySide6.QtGui import QColor, QImage

    from src.preview.widgets.preview_renderer import PreviewFrame, PreviewRenderer

    image = QImage(64, 48, QImage.Format.Format_RGBA8888)
    image.fill(QColor(10, 20, 30))
    frame = PreviewFrame(format="rgba8", width=64, height=48, image=image)
    renderer = PreviewRenderer()
    renderer.set_frame(frame)
    assert renderer._frame is frame and renderer._result_dirty is True
    assert PreviewRenderer._frame_size(frame) == QSize(64, 48)
    assert PreviewRenderer._pixel_bytes(frame) == 64 * 48 * 4


def test_yuv_and_rgba_frames_keep_size_format_and_geometry_at_the_current_dpr(qapp):
    pytest.importorskip("PySide6")
    pytest.importorskip("sli_ui_toolkit")
    from PySide6.QtCore import QSize
    from PySide6.QtGui import QColor, QImage

    from src.preview.widgets.video_preview import VideoPreviewSurface

    surface = VideoPreviewSurface()
    surface.resize(320, 180)
    dpr = float(surface.devicePixelRatioF() or 1.0)
    scale_env = os.environ.get("QT_SCALE_FACTOR")
    if scale_env:
        assert dpr == pytest.approx(float(scale_env)), (
            f"QT_SCALE_FACTOR={scale_env} did not reach the pane: devicePixelRatioF={dpr}")
    else:
        assert dpr == pytest.approx(1.0)

    planes, strides = _planes(64, 48, "yuv420p10le", fill=21)
    surface.set_frame_planes(planes, strides, 64, 48, index=4, pts=1.0,
                             format="yuv420p10le", color_space="bt709", color_range="tv")
    frame = surface._renderer._frame
    assert frame is not None and frame.format == "yuv420p10le"
    assert (frame.width, frame.height) == (64, 48) and frame.strides == strides
    assert len(frame.planes) == 3
    assert all(view.obj is plane for view, plane in zip(frame.planes, planes))
    assert surface._planes_size == (64, 48)
    assert surface._image_size() == (64, 48)

    rect = surface._frame_rect()
    assert rect.width() > 0.0 and rect.height() > 0.0
    assert rect.width() / rect.height() == pytest.approx(64 / 48, abs=1e-4)
    assert rect.width() <= surface.width() + 1e-6 and rect.height() <= surface.height() + 1e-6

    class _Target:
        def pixelSize(self):  # noqa: N802 - QRhi spelling
            return QSize(round(surface.width() * dpr), round(surface.height() * dpr))

    scene = surface._preview_scene(_Target())
    assert scene.dpr == pytest.approx(dpr)
    assert scene.viewport == (float(surface.width()), float(surface.height()))
    assert scene.result_rect.width() == pytest.approx(rect.width(), abs=1e-6)
    assert scene.result_rect.height() == pytest.approx(rect.height(), abs=1e-6)
    assert scene.result_rect.left() == pytest.approx(rect.left(), abs=1e-6)

    image = QImage(40, 30, QImage.Format.Format_RGBA8888)
    image.fill(QColor(10, 20, 30))
    surface.set_frame(image, index=5, media_time=2.0)
    assert surface._planes_size is None, "an RGBA frame replaces a planes picture as before"
    assert surface._renderer._frame.format == "rgba8"
    assert surface._renderer._frame.image is image
    assert surface._image_size() == (40, 30)
    rgba_rect = surface._frame_rect()
    assert rgba_rect.width() / rgba_rect.height() == pytest.approx(40 / 30, abs=1e-4)
    surface.close()
