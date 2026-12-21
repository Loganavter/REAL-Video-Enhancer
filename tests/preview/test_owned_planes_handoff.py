"""W4a: owned immutable plane bytes materialized on the decoding worker.

`pack_frame(..., materialize_buffer=False)` is what the GPU planars callers
(`VideoDecoder._pack_decoded`, `TailReader._decode_available`) use. It still
omits the legacy stacked buffer, but now each plane is an owned immutable
`bytes` object built on the decoding thread, so the renderer's
`_plane_upload_bytes` zero-copy path can accept it unchanged instead of
calling `bytes(plane)` on the GUI thread every paint. These tests are pure
(no GPU, no PyAV): frames are duck-typed stubs like the rest of the preview
suite, and the renderer's upload helper is exercised without a QRhi context.
"""

from __future__ import annotations

import struct

import pytest

from src.preview.transport.frames import pack_frame

# -- stubs -----------------------------------------------------------------------------------------


class _ForeignPlane:
    """PyAV-like plane: a foreign buffer (memoryview.obj is NOT `bytes`) with `line_size`."""

    def __init__(self, data: bytes, line_size: int | None = None) -> None:
        self._data = bytearray(data)
        self.line_size = len(data) if line_size is None else int(line_size)

    def __buffer__(self, flags):  # noqa: ARG002 - buffer protocol spelling (Python 3.12+)
        return memoryview(self._data)


class _OwnedPlane(bytes):
    """A bytes-backed plane with `line_size`: a full read-only memoryview over plain bytes."""

    def __new__(cls, data: bytes, line_size: int | None = None):
        self = super().__new__(cls, data)
        self.line_size = len(data) if line_size is None else int(line_size)
        return self


class _FrameStub:
    """A decoded frame with PyAV-style `planes` (the `_decoder_planes` route)."""

    def __init__(self, width: int, height: int, planes, time=0.75, format_name="yuv420p10le"):
        self.width, self.height, self.time = int(width), int(height), time
        self.planes = list(planes)
        self.format = type("_Format", (), {"name": format_name})()

    def reformat(self, **_kwargs):  # pragma: no cover - tests only use the matching format
        raise AssertionError("pack_frame must not reformat a frame already in the requested format")


class _ArraySlice:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def tobytes(self) -> bytes:
        return self._data


class _ArrayResult:
    """Duck-typed `to_ndarray`: `_array_planes` slices luma/U/V in order."""

    def __init__(self, parts: tuple[bytes, bytes, bytes]) -> None:
        self._parts = list(parts)

    def __getitem__(self, _key):
        return _ArraySlice(self._parts.pop(0))


class _ArrayFrame:
    """`to_ndarray`-only frame: exercises `_array_planes`."""

    def __init__(self, width: int, height: int, parts: tuple[bytes, bytes, bytes], time=0.75):
        self.width, self.height, self.time = int(width), int(height), time
        self._parts = tuple(parts)
        self.formats: list[str] = []

    def to_ndarray(self, format: str):  # noqa: A002 - PyAV's keyword
        self.formats.append(format)
        return _ArrayResult(self._parts)


def _plane_bytes(width: int, height: int, fmt: str, fills=(17, 29, 43)):
    """Three tightly packed plane payloads + strides for a 4:2:0 picture."""
    chroma_w, chroma_h = (width + 1) // 2, (height + 1) // 2
    if fmt == "yuv420p":
        def enc(value: int, count: int) -> bytes:
            return bytes([value]) * count
        strides = (width, chroma_w, chroma_w)
    else:
        def enc(value: int, count: int) -> bytes:
            return struct.pack("<H", value) * count
        strides = (width * 2, chroma_w * 2, chroma_w * 2)
    y = enc(fills[0], width * height)
    u = enc(fills[1], chroma_w * chroma_h)
    v = enc(fills[2], chroma_w * chroma_h)
    return (y, u, v), strides


def _assert_immutable(plane) -> None:
    assert isinstance(plane, bytes)
    assert memoryview(plane).readonly is True
    with pytest.raises(TypeError):
        plane[0] = 0  # type: ignore[index]


# -- materialize_buffer=False: owned bytes on the decoder route ------------------------------------


@pytest.mark.parametrize("fmt", ["yuv420p", "yuv420p10le"])
@pytest.mark.parametrize("size", [(8, 8), (5, 3)], ids=["even", "odd"])
def test_owned_planes_decode_route_returns_bytes_with_exact_content_and_metadata(fmt, size):
    width, height = size
    expected, strides = _plane_bytes(width, height, fmt)
    planes = tuple(_ForeignPlane(data, stride) for data, stride in zip(expected, strides))
    frame = _FrameStub(width, height, planes, time=1.25, format_name=fmt)

    packed = pack_frame(frame, index=11, pixel_format=fmt, pts=1.25,
                        color_space="bt709", color_range="tv", materialize_buffer=False)

    assert packed.buffer is None, "materialize_buffer=False must not build the stacked copy"
    assert packed.format == fmt
    assert (packed.width, packed.height) == (width, height)
    assert packed.stride == strides[0]
    assert packed.strides == strides
    assert packed.index == 11
    assert packed.pts == pytest.approx(1.25)
    assert (packed.color_space, packed.color_range) == ("bt709", "tv")
    assert packed.planes is not None and len(packed.planes) == 3
    for actual, want in zip(packed.planes, expected):
        assert type(actual) is bytes, "each plane is an owned immutable bytes object"
        assert actual == want, "content is byte-identical to the plane view"
        _assert_immutable(actual)


def test_owned_planes_array_route_reuses_the_already_owned_bytes_by_identity():
    width, height = 6, 4
    expected, strides = _plane_bytes(width, height, "yuv420p")
    frame = _ArrayFrame(width, height, expected)

    packed = pack_frame(frame, index=2, pixel_format="yuv420p", materialize_buffer=False)

    assert frame.formats == ["yuv420p"]
    assert packed.buffer is None
    assert packed.strides == strides
    assert len(packed.planes) == 3
    for actual, want in zip(packed.planes, expected):
        assert type(actual) is bytes
        assert actual is want, "a full read-only view over bytes is unwrapped without copying"
        _assert_immutable(actual)


def test_owned_planes_reuses_a_full_readonly_bytes_view_from_the_decoder_route():
    width, height = 4, 4
    expected, strides = _plane_bytes(width, height, "yuv420p")
    owned = tuple(_OwnedPlane(data, stride) for data, stride in zip(expected, strides))
    frame = _FrameStub(width, height, owned, format_name="yuv420p")

    packed = pack_frame(frame, index=3, pixel_format="yuv420p", materialize_buffer=False)

    assert packed.buffer is None
    for actual, backing in zip(packed.planes, owned):
        assert actual is backing, "the view's backing bytes object is reused, not copied"
        assert bytes(actual) == bytes(backing)
        _assert_immutable(actual)


def test_owned_planes_padded_decoder_rows_are_repacked_then_owned_as_bytes():
    """swscale row padding is dropped once on the worker; the tight plane is still owned bytes."""
    width, height = 8, 4
    row_bytes = width  # 8-bit luma
    tight = b"".join(bytes([y]) * row_bytes for y in range(height))
    padded = b"".join(bytes([y]) * row_bytes + b"\xee\xff" for y in range(height))
    chroma_w, chroma_h = (width + 1) // 2, (height + 1) // 2
    chroma_stride = chroma_w
    chroma = bytes([7, 8]) * (chroma_stride * chroma_h // 2)
    frame = _FrameStub(width, height, (
        _ForeignPlane(padded, row_bytes + 2),
        _ForeignPlane(chroma, chroma_stride),
        _ForeignPlane(chroma, chroma_stride),
    ), format_name="yuv420p")

    packed = pack_frame(frame, index=4, pixel_format="yuv420p", materialize_buffer=False)

    assert packed.buffer is None
    assert packed.strides == (row_bytes, chroma_stride, chroma_stride)
    assert packed.planes is not None and len(packed.planes) == 3
    assert type(packed.planes[0]) is bytes
    assert packed.planes[0] == tight, "padding bytes never survive into the uploaded plane"
    for plane in packed.planes:
        _assert_immutable(plane)


def test_owned_planes_partial_writable_and_foreign_views_are_copied_byte_identically():
    width, height = 4, 4
    expected, strides = _plane_bytes(width, height, "yuv420p")
    # Partial view: the plane's backing has trailing bytes beyond the picture slice.
    partial_backing = _OwnedPlane(expected[0] + b"\xaa\xbb\xcc\xdd", strides[0])
    # Writable/foreign backings: bytearray-backed (memoryview.obj is not bytes).
    writable_u = _ForeignPlane(expected[1], strides[1])
    writable_v = _ForeignPlane(expected[2], strides[2])
    frame = _FrameStub(width, height, (partial_backing, writable_u, writable_v),
                       format_name="yuv420p")

    packed = pack_frame(frame, index=5, pixel_format="yuv420p", materialize_buffer=False)

    assert packed.buffer is None
    assert len(packed.planes) == 3
    assert packed.planes[0] == expected[0]
    assert packed.planes[0] is not partial_backing, "a partial view over bytes must be copied"
    assert type(packed.planes[0]) is bytes
    assert packed.planes[1] == expected[1] and type(packed.planes[1]) is bytes
    assert packed.planes[2] == expected[2] and type(packed.planes[2]) is bytes

    # The copies own their bytes: mutating the foreign backing later cannot change the frame.
    writable_u._data[:] = b"\x00" * len(writable_u._data)
    writable_v._data[:] = b"\xff" * len(writable_v._data)
    assert packed.planes[1] == expected[1]
    assert packed.planes[2] == expected[2]
    for plane in packed.planes:
        _assert_immutable(plane)


# -- renderer zero-copy acceptance ---------------------------------------------------------------


def test_each_owned_plane_is_accepted_zero_copy_and_immutable_by_the_renderer():
    pytest.importorskip("PySide6")
    from src.preview.widgets.preview_renderer import _plane_upload_bytes

    width, height = 8, 6
    expected, strides = _plane_bytes(width, height, "yuv420p10le")
    frame = _FrameStub(width, height, tuple(_ForeignPlane(d, s) for d, s in zip(expected, strides)))
    packed = pack_frame(frame, index=6, pixel_format="yuv420p10le", materialize_buffer=False)

    assert packed.planes is not None
    for plane in packed.planes:
        assert isinstance(plane, bytes)
        accepted = _plane_upload_bytes(plane)
        assert accepted is plane, "the renderer hands the owned bytes straight to QRhi with no copy"
        _assert_immutable(plane)


# -- legacy default stays byte-for-byte the old stacked behavior ---------------------------------


def test_default_pack_frame_still_builds_the_stacked_buffer_and_keeps_views():
    width, height = 5, 3
    fmt = "yuv420p10le"
    expected, strides = _plane_bytes(width, height, fmt)
    frame = _FrameStub(width, height, tuple(_ForeignPlane(d, s) for d, s in zip(expected, strides)),
                       format_name=fmt)

    packed = pack_frame(frame, index=7, pixel_format=fmt, color_space="bt709", color_range="tv")

    assert packed.buffer == b"".join(expected), "the stacked layout is Y then U then V, unchanged"
    assert packed.format == fmt and (packed.width, packed.height) == (width, height)
    assert packed.strides == strides and packed.stride == strides[0]
    assert packed.index == 7 and packed.pts == pytest.approx(0.75)
    assert packed.planes is not None and len(packed.planes) == 3
    assert all(isinstance(plane, memoryview) for plane in packed.planes), (
        "the default path leaves the planes as the existing views")
    assert [bytes(plane) for plane in packed.planes] == list(expected)


def test_default_array_route_is_unchanged_and_rgb24_ignores_materialize_flag():
    width, height = 6, 4
    expected, strides = _plane_bytes(width, height, "yuv420p")
    frame = _ArrayFrame(width, height, expected)

    packed = pack_frame(frame, index=8, pixel_format="yuv420p")

    assert packed.buffer == b"".join(expected)
    assert packed.strides == strides
    assert all(isinstance(plane, memoryview) for plane in packed.planes)

    class _RgbFrame:
        width, height, time = 3, 1, 2.5

        def to_ndarray(self, format: str):  # noqa: A002
            assert format == "rgb24"
            return type("_P", (), {"tobytes": staticmethod(lambda: bytes([1, 2, 3, 4, 5, 6]))})()

    rgb = pack_frame(_RgbFrame(), index=9, materialize_buffer=False)
    assert rgb.format == "rgb24"
    assert rgb.buffer == bytes([1, 2, 3, 4, 5, 6])
    assert rgb.planes is None and rgb.strides is None
