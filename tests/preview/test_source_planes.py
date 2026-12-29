"""Wave B1: the compare's source half as a format-neutral preview frame (planar YUV planes on the GPU path).

Everything here is offscreen: the register/snapshot contract, the format selector, the pure plane crop, the
presenter passing a snapshot unchanged, and the pane handing a planar `PreviewFrame` to the renderer without a
QImage conversion/scale. The pixels' GPU-vs-CPU parity (shader `yuv.frag` against the H.273 CPU reference on a real
QRhi context) is the supervisor's live gate, not an offscreen assertion.
"""

from __future__ import annotations

import struct
import types
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QObject, Signal  # noqa: E402
from PySide6.QtGui import QColor, QImage  # noqa: E402

from src.preview.crop import crop_planes  # noqa: E402
from src.preview.source_register import SourcePicture, SourceRegister  # noqa: E402
from src.preview.transport.frames import (  # noqa: E402
    FrameRef,
    choose_pixel_format,
    probe_stream_format,
    rgb24_buffer,
)
from src.preview.use_cases import present  # noqa: E402
from src.preview.use_cases import transport as transport_use_case  # noqa: E402


# -- helpers -----------------------------------------------------------------------------------------


def _planes(width: int, height: int, *, fmt: str = "yuv420p10le", fill: int = 17):
    """Three tightly packed planes for a 4:2:0 picture, sized by the real plane geometry."""
    chroma_w, chroma_h = (width + 1) // 2, (height + 1) // 2
    if fmt == "yuv420p":
        sample = lambda n: bytes([fill]) * n  # noqa: E731
        strides = (width, chroma_w, chroma_w)
    else:
        sample = lambda n: struct.pack("<H", fill) * n  # noqa: E731
        strides = (width * 2, chroma_w * 2, chroma_w * 2)
    planes = (sample(width * height), sample(chroma_w * chroma_h), sample(chroma_w * chroma_h))
    return planes, strides


def _preview_frame(width: int = 16, height: int = 9, *, fmt: str = "yuv420p10le", pts: float = 1.0,
                   index: int = 3, fill: int = 17):
    from src.preview.widgets.preview_renderer import PreviewFrame

    planes, strides = _planes(width, height, fmt=fmt, fill=fill)
    return PreviewFrame(
        format=fmt,
        width=width,
        height=height,
        pts=pts,
        index=index,
        planes=tuple(memoryview(plane) for plane in planes),
        strides=strides,
        color_space="bt709",
        color_range="tv",
    )


def _picture(width: int = 32, height: int = 18, colour: str = "#204060") -> QImage:
    image = QImage(width, height, QImage.Format.Format_RGBA8888)
    image.fill(QColor(colour))
    return image


class _Pane:
    """The pane's public source API; every snapshot is kept as handed over (no conversion)."""

    def __init__(self, *, moment: float | None = 1.0, mode: str = "sbs") -> None:
        self.moment = moment
        self.mode = mode
        self.sources: list = []

    def shown_moment(self):
        return self.moment

    def shown_time(self):
        return self.moment

    def shown(self):
        return ("frame", 1)

    def view_mode(self):
        return self.mode

    def set_source(self, snapshot) -> None:
        self.sources.append(snapshot)


# -- SourcePicture / SourceRegister ------------------------------------------------------------------


def test_source_picture_accepts_a_planar_frame_and_keeps_the_qimage_compat():
    image = _picture(8, 6)
    # Positional and keyword QImage spellings stay valid (the compat adapter's callers).
    old_positional = SourcePicture(1.0, image, "decoder", 2)
    old_keyword = SourcePicture(moment=1.0, picture=image, origin="decoder", generation=2)
    assert old_positional.picture is image and old_positional.frame is None
    assert old_keyword == old_positional

    frame = _preview_frame()
    planar = SourcePicture(moment=1.0, origin="decoder", generation=4, frame=frame)
    assert planar.frame is frame and planar.picture is None
    assert SourcePicture(moment=1.0, picture=None, origin="decoder", generation=4, frame=frame) == planar


def test_source_picture_refuses_neither_or_both_picture_spellings():
    image = _picture(8, 6)
    frame = _preview_frame()
    with pytest.raises(ValueError, match="exactly one of picture or frame"):
        SourcePicture(moment=1.0, origin="decoder")
    with pytest.raises(ValueError, match="exactly one of picture or frame"):
        SourcePicture(moment=1.0, picture=image, origin="decoder", frame=frame)


def test_register_offer_and_picture_for_hold_a_frame_snapshot():
    register = SourceRegister(4)
    frame = _preview_frame(pts=2.0)
    snapshot = register.offer(2.0, frame=frame, origin="decoder", generation=5)
    assert snapshot is not None and snapshot.frame is frame and snapshot.picture is None
    held = register.picture_for(2.0, 1.0 / 48.0, generation=5)
    assert held is not None and held.frame is frame
    assert register.picture_for(2.0, 1.0 / 48.0, generation=6) is None, "generation identity is unchanged"
    assert register.offer(2.0, None, "decoder") is None, "an offer with neither spelling is refused as before"
    with pytest.raises(ValueError):
        register.offer(2.0, picture=_picture(4, 4), origin="decoder", frame=frame)


# -- presenter ---------------------------------------------------------------------------------------


def _present_owner(pane, register, *, generation: int = 0):
    owner = SimpleNamespace(
        page_handles=SimpleNamespace(proc=SimpleNamespace(previewLabel=pane)),
        _source_register=register,
        _result_generation=int(generation),
        _source_tolerance=lambda: 0.5 / 24.0,
        _compare_playhead=lambda: float(pane.moment or 0.0),
        _preview_playhead=0.0,
        sink_source=lambda: "file",
    )
    return owner


def test_sync_compare_source_hands_the_frame_snapshot_to_the_pane_unchanged():
    pane = _Pane(moment=1.0)
    register = SourceRegister(8)
    frame = _preview_frame(pts=1.0)
    register.offer(1.0, frame=frame, origin="decoder", generation=0)

    present.sync_compare_source(_present_owner(pane, register))

    assert len(pane.sources) == 1
    snapshot = pane.sources[0]
    assert snapshot is not None and snapshot.frame is frame
    assert snapshot.picture is None
    assert snapshot.moment == pytest.approx(1.0)


def test_handover_retention_keeps_a_frame_source_and_its_generation():
    pane = _Pane(moment=30.989)
    frame = _preview_frame(pts=30.989)
    pane._original = frame
    pane._original_time = 30.989
    pane._painted_generation = 9
    pane._pair = types.SimpleNamespace(cleared=False)

    present.sync_compare_source(_present_owner(pane, SourceRegister(8), generation=12))

    assert len(pane.sources) == 1
    snapshot = pane.sources[0]
    assert snapshot is not None and snapshot.frame is frame
    assert snapshot.generation == 9, "the retained frame must carry the generation of the picture on screen"


def test_publication_pair_still_builds_a_qimage_snapshot():
    pane = _Pane(moment=2.0)
    image = _picture(16, 9)
    tab = SimpleNamespace(sink_source=lambda: "file", _result_generation=3,
                          _source_tolerance=lambda: 0.02)

    assert present.paint_publication_pair(tab, pane, 2.0, image) is True
    snapshot = pane.sources[-1]
    assert snapshot is not None and snapshot.picture is image and snapshot.frame is None
    assert snapshot.origin == "publication" and snapshot.generation == 3


# -- decoder format selector / compare decoder open ------------------------------------------------


@pytest.mark.parametrize("stream_format,prefer_planar,expected", [
    ("yuv420p", True, "yuv420p"),
    ("yuvj420p", True, "yuv420p"),
    ("yuv420p10le", True, "yuv420p10le"),
    ("p010le", True, "yuv420p10le"),
    ("yuv422p", True, "yuv422p"),
    ("yuvj422p", True, "yuv422p"),
    ("yuv422p10le", True, "yuv422p10le"),
    ("p210le", True, "yuv422p10le"),
    ("yuv444p", True, "yuv444p"),
    ("yuvj444p", True, "yuv444p"),
    ("yuv444p10le", True, "yuv444p10le"),
    ("p410le", True, "yuv444p10le"),
    ("rgb24", True, "rgb24"),
    (None, True, "rgb24"),
    ("", True, "rgb24"),
    ("nv12", True, "rgb24"),
    ("yuv420p10le", False, "rgb24"),
    ("yuv420p", False, "rgb24"),
    ("yuv422p", False, "rgb24"),
    ("yuv444p10le", False, "rgb24"),
])
def test_choose_pixel_format_selects_planar_layouts_on_a_gpu_pane(stream_format, prefer_planar, expected):
    assert choose_pixel_format(stream_format, prefer_planar=prefer_planar) == expected


def test_probe_stream_format_returns_none_when_pyav_or_the_path_is_absent():
    assert probe_stream_format("") is None
    assert probe_stream_format("/nonexistent/clip.mkv") is None


class _GpuPane(_Pane):
    def set_frame(self, *args, **kwargs):
        pass


class _RasterPane(_Pane):
    pass


class _FakeDecoder(QObject):
    frame_ready = Signal(object)
    trace = Signal(str)
    error = Signal(str)
    opened = Signal(float, float, float)

    def __init__(self, **kwargs) -> None:
        super().__init__()
        self.kwargs = kwargs
        self.path = None

    def set_trace(self, on) -> None:
        pass

    def open(self, path) -> bool:
        self.path = path
        return True

    def close(self) -> None:
        pass

    def moveToThread(self, thread) -> None:
        pass


class _FakeThread:
    def start(self) -> None:
        pass

    def quit(self) -> None:
        pass

    def wait(self, ms: int = 0) -> bool:
        return True


class _Host:
    def __init__(self, pane, path: str = "/in/clip.mkv", box=(640, 360)) -> None:
        self._pane = pane
        self._path = path
        self._box = box

    def pane(self):
        return self._pane

    def _compare_source_path(self):
        return self._path

    def _pane_display_box(self):
        return self._box


def _open_compare_decoder(monkeypatch, pane, stream_format):
    from src.preview import compare as compare_module
    from src.preview.compare import CompareController

    seen = []
    decoders = []

    def fake_decoder(**kwargs):
        decoder = _FakeDecoder(**kwargs)
        seen.append(kwargs)
        decoders.append(decoder)
        return decoder

    probed = []
    monkeypatch.setattr("src.preview.transport.frames.probe_stream_format",
                        lambda path: probed.append(path) or stream_format)
    monkeypatch.setattr("src.preview.transport.decode.VideoDecoder", fake_decoder)
    monkeypatch.setattr("PySide6.QtCore.QThread", _FakeThread)
    controller = CompareController(_Host(pane))
    assert controller.open_source_decoder() is True
    return controller, seen[0], probed


def test_compare_decoder_requests_planar_native_planes_on_a_gpu_pane(monkeypatch):
    for stream_format, expected in (("yuv420p10le", "yuv420p10le"), ("yuv420p", "yuv420p"),
                                    ("yuv422p", "yuv422p"), ("yuv422p10le", "yuv422p10le"),
                                    ("yuv444p", "yuv444p"), ("yuv444p10le", "yuv444p10le")):
        controller, kwargs, probed = _open_compare_decoder(monkeypatch, _GpuPane(), stream_format)
        try:
            assert kwargs["pixel_format"] == expected
            assert kwargs["max_size"] is None, "GPU planar source keeps native planes; the shader scales, no CPU box"
            assert kwargs["content_time"] is True
            assert probed == ["/in/clip.mkv"]
        finally:
            controller.stop_source_decoder()


def test_compare_decoder_stays_rgb24_for_non_planar_on_a_gpu_pane(monkeypatch):
    for stream_format in ("rgb24", None, "nv12"):
        controller, kwargs, _ = _open_compare_decoder(monkeypatch, _GpuPane(), stream_format)
        try:
            assert kwargs["pixel_format"] == "rgb24"
            assert kwargs["max_size"] == (640, 360), "rgb24 fallback keeps the pane-box scale"
        finally:
            controller.stop_source_decoder()


def test_compare_decoder_stays_rgb24_and_skips_the_probe_on_a_raster_pane(monkeypatch):
    probed = []
    monkeypatch.setattr("src.preview.transport.frames.probe_stream_format",
                        lambda path: probed.append(path) or "yuv420p10le")
    monkeypatch.setattr("src.preview.transport.decode.VideoDecoder", lambda **kw: _FakeDecoder(**kw))
    monkeypatch.setattr("PySide6.QtCore.QThread", _FakeThread)
    from src.preview.compare import CompareController

    controller = CompareController(_Host(_RasterPane()))
    try:
        assert controller.open_source_decoder() is True
        assert probed == [], "a raster pane never asks the selector: rgb24 is requested by construction"
        assert controller._source_decoder.kwargs["pixel_format"] == "rgb24"
        assert controller._source_decoder.kwargs["max_size"] == (640, 360)
    finally:
        controller.stop_source_decoder()


# -- plane crop --------------------------------------------------------------------------------------


def _gradient_picture(width: int, height: int, fmt: str):
    """A luma gradient with a constant neutral chroma, tight planar bytes + strides."""
    sample_bytes = 1 if fmt == "yuv420p" else 2
    chroma_w, chroma_h = (width + 1) // 2, (height + 1) // 2
    neutral = 128 if fmt == "yuv420p" else 512
    base = 16 if fmt == "yuv420p" else 64
    step = 2 if fmt == "yuv420p" else 4

    def enc(value: int) -> bytes:
        return bytes([value & 0xFF]) if sample_bytes == 1 else struct.pack("<H", value)

    y_rows = [b"".join(enc(base + (row * width + col) * step) for col in range(width))
              for row in range(height)]
    y = b"".join(y_rows)
    c_row = enc(neutral) * chroma_w
    u = c_row * chroma_h
    v = c_row * chroma_h
    return (y, u, v), (width * sample_bytes, chroma_w * sample_bytes, chroma_w * sample_bytes)


class _PlanarStub:
    def __init__(self, width, height, fmt, planes, strides):
        self.width, self.height = int(width), int(height)
        self.format = SimpleNamespace(name=fmt)
        self.planes = [memoryview(plane) for plane in planes]
        self.strides = tuple(strides)


def _raw_plane_rows(plane: bytes, stride: int, rows: int, cols: int, sample_bytes: int, row0: int, col0: int):
    return b"".join(
        plane[(row0 + r) * stride + col0 * sample_bytes:
              (row0 + r) * stride + (col0 + cols) * sample_bytes]
        for r in range(rows))


@pytest.mark.parametrize("fmt", ["yuv420p", "yuv420p10le"])
@pytest.mark.parametrize("region", [(2, 2, 4, 2), (1, 1, 3, 3), (0, 0, 5, 4), (3, 1, 2, 3)])
def test_crop_planes_preserves_layout_and_maps_420_chroma(fmt, region):
    width, height = 8, 6
    planes, strides = _gradient_picture(width, height, fmt)
    x, y, w, h = region
    out_planes, out_strides, out_w, out_h = crop_planes(planes, strides, width, height, region, pixel_format=fmt)

    sample_bytes = 1 if fmt == "yuv420p" else 2
    assert (out_w, out_h) == (w, h)
    cw, ch = (w + 1) // 2, (h + 1) // 2
    assert out_strides == (w * sample_bytes, cw * sample_bytes, cw * sample_bytes)
    assert len(out_planes) == 3 and all(len(p) == n for p, n in zip(
        out_planes, (w * h * sample_bytes, cw * ch * sample_bytes, cw * ch * sample_bytes)))
    assert bytes(out_planes[0]) == _raw_plane_rows(planes[0], strides[0], h, w, sample_bytes, y, x)
    cx, cy = x // 2, y // 2
    for index in (1, 2):
        assert bytes(out_planes[index]) == _raw_plane_rows(
            planes[index], strides[index], ch, cw, sample_bytes, cy, cx)


def test_crop_planes_none_passes_the_same_plane_objects_through():
    planes, strides = _gradient_picture(7, 5, "yuv420p10le")
    out_planes, out_strides, out_w, out_h = crop_planes(
        planes, strides, 7, 5, None, pixel_format="yuv420p10le")
    assert (out_w, out_h, out_strides) == (7, 5, strides)
    assert out_planes[0] is planes[0]


@pytest.mark.parametrize("fmt", ["yuv420p", "yuv420p10le"])
@pytest.mark.parametrize("region", [(2, 2, 4, 2), (1, 1, 3, 3)])
def test_cropped_planes_convert_to_the_same_pixels_as_a_qimage_crop(fmt, region):
    """For a luma gradient with flat neutral chroma, the planar crop's RGB equals the QImage crop's pixels."""
    pytest.importorskip("numpy")
    width, height = 8, 6
    planes, strides = _gradient_picture(width, height, fmt)
    full = _PlanarStub(width, height, fmt, planes, strides)
    full_rgb = rgb24_buffer(full, color_space="bt709", color_range="tv")
    full_image = QImage(full_rgb, width, height, width * 3, QImage.Format.Format_RGB888).copy()
    x, y, w, h = region
    expected = full_image.copy(x, y, w, h).convertToFormat(QImage.Format.Format_RGBA8888)

    cropped_planes, cropped_strides, out_w, out_h = crop_planes(
        planes, strides, width, height, region, pixel_format=fmt)
    cropped = _PlanarStub(out_w, out_h, fmt, cropped_planes, cropped_strides)
    cropped_rgb = rgb24_buffer(cropped, color_space="bt709", color_range="tv")
    actual = QImage(cropped_rgb, out_w, out_h, out_w * 3, QImage.Format.Format_RGB888).convertToFormat(
        QImage.Format.Format_RGBA8888)

    assert actual.size() == expected.size()
    assert actual.constBits().tobytes() == expected.constBits().tobytes()


def _gradient_picture_for(width: int, height: int, fmt: str):
    """A luma gradient with flat neutral chroma, sized by the format's layout."""
    from src.preview.transport.frames import SAMPLE_BYTES, plane_sizes

    sample_bytes = SAMPLE_BYTES[fmt]
    (luma_w, luma_h), (chroma_w, chroma_h) = plane_sizes(fmt, width, height)
    neutral = 128 if sample_bytes == 1 else 512
    base = 16 if sample_bytes == 1 else 64
    step = 2 if sample_bytes == 1 else 4

    def enc(value: int) -> bytes:
        return bytes([value & 0xFF]) if sample_bytes == 1 else struct.pack("<H", value)

    y_rows = [b"".join(enc(base + (row * luma_w + col) * step) for col in range(luma_w))
              for row in range(luma_h)]
    y = b"".join(y_rows)
    c_row = enc(neutral) * chroma_w
    u = c_row * chroma_h
    v = c_row * chroma_h
    return (y, u, v), (luma_w * sample_bytes, chroma_w * sample_bytes, chroma_w * sample_bytes)


@pytest.mark.parametrize("fmt", ["yuv422p", "yuv444p", "yuv422p10le", "yuv444p10le"])
@pytest.mark.parametrize("region", [(2, 2, 4, 2), (1, 1, 3, 3), (0, 0, 5, 4), (3, 1, 2, 3)])
def test_crop_planes_preserves_422_and_444_layouts_and_odd_regions(fmt, region):
    from src.preview.transport.frames import SAMPLE_BYTES, planar_layout

    width, height = 9, 6  # odd width exercises ceil(w/hsub) for 4:2:2
    planes, strides = _gradient_picture_for(width, height, fmt)
    x, y, w, h = region
    out_planes, out_strides, out_w, out_h = crop_planes(
        planes, strides, width, height, region, pixel_format=fmt)

    hsub, vsub, _depth, _shift = planar_layout(fmt)
    sample_bytes = SAMPLE_BYTES[fmt]
    cw, ch = (w + hsub - 1) // hsub, (h + vsub - 1) // vsub
    assert (out_w, out_h) == (w, h)
    assert out_strides == (w * sample_bytes, cw * sample_bytes, cw * sample_bytes)
    assert len(out_planes) == 3 and all(
        len(p) == n for p, n in zip(out_planes, (w * h * sample_bytes, cw * ch * sample_bytes,
                                                  cw * ch * sample_bytes)))
    assert bytes(out_planes[0]) == _raw_plane_rows(planes[0], strides[0], h, w, sample_bytes, y, x)
    cx, cy = x // hsub, y // vsub
    for index in (1, 2):
        assert bytes(out_planes[index]) == _raw_plane_rows(
            planes[index], strides[index], ch, cw, sample_bytes, cy, cx)


@pytest.mark.parametrize("fmt", ["yuv422p10le", "yuv444p10le"])
def test_cropped_422_444_planes_convert_to_the_same_pixels_as_a_qimage_crop(fmt):
    pytest.importorskip("numpy")
    width, height = 8, 6
    region = (2, 2, 4, 2)
    planes, strides = _gradient_picture_for(width, height, fmt)
    full = _PlanarStub(width, height, fmt, planes, strides)
    full_rgb = rgb24_buffer(full, color_space="bt709", color_range="tv")
    full_image = QImage(full_rgb, width, height, width * 3, QImage.Format.Format_RGB888).copy()
    x, y, w, h = region
    expected = full_image.copy(x, y, w, h).convertToFormat(QImage.Format.Format_RGBA8888)

    cropped_planes, cropped_strides, out_w, out_h = crop_planes(
        planes, strides, width, height, region, pixel_format=fmt)
    cropped = _PlanarStub(out_w, out_h, fmt, cropped_planes, cropped_strides)
    cropped_rgb = rgb24_buffer(cropped, color_space="bt709", color_range="tv")
    actual = QImage(cropped_rgb, out_w, out_h, out_w * 3, QImage.Format.Format_RGB888).convertToFormat(
        QImage.Format.Format_RGBA8888)

    assert actual.constBits().tobytes() == expected.constBits().tobytes()


def test_crop_planes_refuses_a_region_outside_the_picture():
    planes, strides = _gradient_picture(8, 6, "yuv420p")
    with pytest.raises(ValueError):
        crop_planes(planes, strides, 8, 6, (7, 0, 2, 1), pixel_format="yuv420p")


# -- transport.on_original_frame planar path ---------------------------------------------------------


def _transport_owner(register, pane, box=None):
    owner = SimpleNamespace(
        page_handles=SimpleNamespace(proc=SimpleNamespace(previewLabel=pane)),
        _source_register=register,
        _result_generation=0,
        _compare_ask_generation=None,
        _source_crop_for_pane=lambda: box,
        _source_crop=None,
        _source_decoder=None,
        _compare_watch=None,
        _log_source_crop_unknown=lambda reason: None,
        _source_tolerance=lambda: 0.5 / 24.0,
        _preview_playhead=0.0,
        _compare_playhead=lambda: 1.0,
        _compare_fill_stats={},
        _compare_fill_note_arrival=lambda: None,
        _source_fill=lambda playhead: None,
        sink_source=lambda: "file",
    )
    owner._sync_compare_source = lambda: present.sync_compare_source(owner)
    return owner


def test_on_original_frame_offers_a_planar_frame_without_building_a_qimage(monkeypatch, qapp):
    import PySide6.QtGui as qt_gui

    class _BombQImage:
        def __init__(self, *args, **kwargs):
            raise AssertionError("a planar source arrival must not construct a QImage")

    monkeypatch.setattr(qt_gui, "QImage", _BombQImage)
    width, height = 8, 6
    planes, strides = _gradient_picture(width, height, "yuv420p10le")
    frame = FrameRef(buffer=b"", width=width, height=height, format="yuv420p10le", stride=strides[0],
                     pts=1.0, index=5, planes=planes, strides=strides,
                     color_space="bt709", color_range="tv")
    register = SourceRegister(8)
    pane = _Pane(moment=1.0, mode="sbs")
    owner = _transport_owner(register, pane)

    transport_use_case.on_original_frame(owner, frame)

    held = register.picture_for(1.0, 1.0 / 48.0, generation=0)
    assert held is not None and held.picture is None and held.frame is not None
    assert held.frame.format == "yuv420p10le" and (held.frame.width, held.frame.height) == (8, 6)
    assert held.frame.planes[0].obj is planes[0], "an uncropped planar arrival keeps the decoder's plane views"
    assert pane.sources and pane.sources[-1] is not None
    assert pane.sources[-1].frame is held.frame


def test_on_original_frame_crops_planar_planes_with_the_reported_box(monkeypatch, qapp):
    import PySide6.QtGui as qt_gui

    class _BombQImage:
        def __init__(self, *args, **kwargs):
            raise AssertionError("a planar cropped arrival must not construct a QImage")

    monkeypatch.setattr(qt_gui, "QImage", _BombQImage)
    width, height = 8, 6
    planes, strides = _gradient_picture(width, height, "yuv420p")
    frame = FrameRef(buffer=b"", width=width, height=height, format="yuv420p", stride=strides[0],
                     pts=1.0, index=5, planes=planes, strides=strides,
                     color_space="bt709", color_range="tv")
    register = SourceRegister(8)
    pane = _Pane(moment=1.0, mode="sbs")
    # The backend box is (w, h, x, y).
    owner = _transport_owner(register, pane, box=(4, 2, 2, 2))

    transport_use_case.on_original_frame(owner, frame)

    held = register.picture_for(1.0, 1.0 / 48.0, generation=0)
    assert held is not None and held.frame is not None
    cropped = held.frame
    assert (cropped.width, cropped.height) == (4, 2)
    assert cropped.strides == (4, 2, 2)
    expected_planes, expected_strides, _, _ = crop_planes(planes, strides, width, height, (2, 2, 4, 2),
                                                          pixel_format="yuv420p")
    assert [bytes(p) for p in cropped.planes] == [bytes(p) for p in expected_planes]
    assert cropped.strides == expected_strides


def test_on_original_frame_rgb24_path_still_hands_a_qimage_to_a_legacy_raster_pane(qapp):
    class LegacyPane:
        def __init__(self):
            self.originals = []
            self._shown_time = None

        def shown_moment(self):
            return None

        def set_original(self, image, *, media_time=None, index=None):
            self.originals.append((image, media_time, index))

    pixels = bytes((255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255,
                    255, 255, 0, 0, 255, 255, 255, 0, 255, 0, 0, 0))
    rgb = types.SimpleNamespace(buffer=pixels, width=4, height=2, stride=12, pts=1.0, index=0)
    pane = LegacyPane()
    owner = _transport_owner(None, pane)

    transport_use_case.on_original_frame(owner, rgb)

    assert len(pane.originals) == 1
    image, media_time, index = pane.originals[0]
    assert isinstance(image, QImage)
    assert image.pixelColor(0, 0) == QColor(255, 0, 0)
    assert media_time == pytest.approx(1.0) and index == 0


# -- VideoPreviewSurface planar source ---------------------------------------------------------------


@pytest.fixture()
def surface(qapp):
    from src.preview.widgets.video_preview import VideoPreviewSurface

    pane = VideoPreviewSurface()
    pane.resize(800, 600)
    yield pane
    pane.close()


def test_set_source_accepts_a_planar_frame_without_qimage_conversion_or_scale(monkeypatch, surface):
    import src.preview.widgets.video_preview as video_preview

    result = _picture(32, 18)
    surface.set_view_mode("sbs")
    surface.set_frame(result, index=1, media_time=1.0)

    def _bomb(*args, **kwargs):
        raise AssertionError("planar source snapshot must not convert or scale through QImage")

    monkeypatch.setattr(video_preview, "_rgba8888", _bomb)
    frame = _preview_frame(16, 9, fmt="yuv420p10le", pts=1.0, index=3)
    surface.set_source(SourcePicture(moment=1.0, picture=None, origin="decoder", generation=0, frame=frame))

    assert surface._original is frame
    assert surface.original_shown_time() == pytest.approx(1.0)
    assert surface._source_size() == (16, 9), "the source keeps its native planar size; the GPU scales it"
    painted = surface._pair.painted()
    assert painted is not None and painted.source is not None and painted.source.frame is frame
    assert surface._renderer._original is frame, "the planar frame reaches the renderer's set_original unchanged"


def test_planar_source_geometry_keeps_the_result_screen_box(surface):
    result = _picture(32, 18)
    surface.set_view_mode("sbs")
    surface.set_frame(result, index=1, media_time=1.0)
    frame = _preview_frame(16, 9, fmt="yuv420p10le", pts=1.0, index=3)
    surface.set_source(SourcePicture(moment=1.0, picture=None, origin="decoder", generation=0, frame=frame))

    result_rect = surface._frame_rect()
    original_rect = surface._original_rect()
    assert original_rect.width() == pytest.approx(result_rect.width())
    assert original_rect.height() == pytest.approx(result_rect.height())
    assert surface._source_size() == (16, 9)
    assert surface._pair_on_screen() is True
