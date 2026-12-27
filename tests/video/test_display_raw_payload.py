"""The preview pane still shows the result when the int8 tail hands over a packed payload.

The int8 tail can write the pipe payload itself (`RVE_TAIL_YUV` / `RVE_TAIL_YUV10`): one flat 1-D
uint8 yuv420p or uint16 yuv420p10le buffer instead of an RGB image. `DisplayStager` used to refuse that
shape outright, so the preview pane stopped receiving result pictures on the payload path. These tests
pin the decode: the planes are expanded to RGB with the limited-range matrix the tail used, and the
stager reports the frame's geometry as readable.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from backend.rve_backend.pytorch.torch_utils import TorchUtils  # noqa: E402
from backend.rve_backend.utils.DisplayStager import DisplayStager  # noqa: E402
from backend.rve_backend.utils import DisplayStager as DS  # noqa: E402


class _RawFrame:
    def __init__(self, tensor, width, height, matrix="bt709"):
        self._tensor = tensor
        self.width = width
        self.height = height
        self.yuv10_matrix = matrix

    def _is_raw_payload(self):
        return True


def _utils():
    utils = TorchUtils.__new__(TorchUtils)
    utils.sync_all_streams = lambda: None
    return utils


def _pack(rgb, bits):
    utils = _utils()
    arr = utils.tensor_to_yuv420p10(rgb) if bits == 10 else utils.tensor_to_yuv420p(rgb)
    dtype = torch.uint16 if bits == 10 else torch.uint8
    return torch.from_numpy(arr).to(dtype)


def _solid(rgb, h=8, w=8):
    t = torch.zeros(1, 3, h, w, dtype=torch.float32)
    for c, v in enumerate(rgb):
        t[0, c] = v
    return t


@pytest.mark.parametrize("bits", [8, 10])
def test_a_packed_payload_decodes_back_to_its_colour_for_the_preview(bits):
    stager = DisplayStager(16, 16)
    rgb = _solid((1.0, 0.25, 0.5))
    payload = _pack(rgb, bits)
    frame = _RawFrame(payload, 8, 8)
    assert stager._source_picture(torch, frame) == (8, 8)
    decoded = stager._raw_payload_picture(torch, frame)
    assert decoded is not None and tuple(decoded.shape) == (1, 3, 8, 8)
    got = decoded[0].mean(dim=(1, 2))
    want = torch.tensor([1.0, 0.25, 0.5])
    assert float((got - want).abs().max()) < 0.02, (bits, got)


def test_the_10bit_decode_uses_the_frames_matrix():
    stager = DisplayStager(16, 16)
    lr = torch.zeros(1, 3, 8, 8)
    lr[0, 0] = 0.8                                   # red: bt709 and bt2020 Y differ
    payload = _pack(lr, 10)
    f709 = _RawFrame(payload, 8, 8, matrix="bt709")
    f2020 = _RawFrame(payload, 8, 8, matrix="bt2020")
    a = stager._raw_payload_picture(torch, f709)
    b = stager._raw_payload_picture(torch, f2020)
    assert a is not None and b is not None
    assert float((a - b).abs().max()) > 0.01


def test_a_raw_payload_of_the_wrong_size_is_refused_not_decoded():
    stager = DisplayStager(16, 16)
    frame = _RawFrame(torch.zeros(10, dtype=torch.uint16), 8, 8)
    assert stager._raw_payload_picture(torch, frame) is None
