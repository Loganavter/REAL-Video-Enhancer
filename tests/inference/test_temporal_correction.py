"""The reuse correction, unit-tested on tiny tensors: zero change means zero correction, and the
low-frequency part is passed at unit gain.

The numbers the shipped correction is held to are in harness/docs/wsp/verified/reuse-decision-statistic.txt; these tests
only pin the algebra, because a correction that silently adds the wrong term is indistinguishable from a good one
until a frame is rendered.
"""
import pytest

torch = pytest.importorskip("torch")

from backend.src.utils.TemporalCorrection import ReferenceFrameCorrector


def pair(h=16, w=16, value=0.5, dtype=torch.float32):
    lr = torch.full((1, 3, h, w), value, dtype=dtype)
    hr = torch.full((1, 3, 2 * h, 2 * w), value, dtype=dtype)
    return hr, lr


def test_no_correction_without_a_seeded_pair():
    c = ReferenceFrameCorrector()
    _, lr = pair()
    assert c.correct(lr) is None
    assert c.refused == 1


def test_unchanged_frame_is_not_modified():
    c = ReferenceFrameCorrector()
    hr, lr = pair()
    c.seed(hr, lr)
    out = c.correct(lr.clone())
    assert out is not None
    assert torch.allclose(out, hr, atol=1e-6)


def test_a_flat_shift_is_passed_at_unit_gain_at_least():
    """A constant change is entirely low-frequency: the correction must move the frame by the same amount
    (the flat mask may add the grain gain on top, so the check is a range, not an equality)."""
    c = ReferenceFrameCorrector()
    hr, lr = pair(value=0.50)
    c.seed(hr, lr)
    shifted = lr + 0.10
    out = c.correct(shifted)
    delta = float((out - hr).mean())
    assert 0.095 <= delta <= 0.14, delta
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_the_base_is_the_previous_emitted_frame_not_the_seed():
    """Recursion: the second correction must build on the first output, not on the cached model frame."""
    c = ReferenceFrameCorrector()
    hr, lr = pair(value=0.30)
    c.seed(hr, lr)
    first = c.correct(lr + 0.10)
    second = c.correct(lr + 0.20)
    assert float(second.mean()) > float(first.mean()) + 0.05


def test_shape_change_refuses_instead_of_crashing():
    c = ReferenceFrameCorrector()
    hr, lr = pair()
    c.seed(hr, lr)
    assert c.correct(torch.zeros(1, 3, 8, 8)) is None
    assert c.refused == 1


def test_the_mask_only_adds_gain_where_the_frame_is_flat_and_small_delta():
    """A high-contrast edge and a large delta must both fall back to unit gain."""
    c = ReferenceFrameCorrector(alpha=2.0)
    hr = torch.full((1, 3, 16, 16), 0.5)
    lr = torch.zeros(1, 3, 8, 8)
    lr[..., ::2] = 1.0                       # strong gradient everywhere
    c.seed(hr, lr)
    shifted = lr + 0.02                      # small delta, but the gradient veto fires
    out = c.correct(shifted)
    delta = float((out - hr).mean())
    # without the mask a 0.02 step would read up to 0.04; with it, ~0.02
    assert delta < 0.03, delta


# -- integer scales --------------------------------------------------------------------
# The scale is read from the pair, not assumed: 4x is the common model scale, so a 2x-only
# corrector would refuse the correction on most user configurations.

def scaled_pair(scale, h=8, w=8, value=0.5, dtype=torch.float32):
    lr = torch.full((1, 3, h, w), value, dtype=dtype)
    hr = torch.full((1, 3, scale * h, scale * w), value, dtype=dtype)
    return hr, lr


@pytest.mark.parametrize("scale", [2, 3, 4])
def test_any_integer_scale_is_corrected_at_that_scale(scale):
    c = ReferenceFrameCorrector()
    hr, lr = scaled_pair(scale)
    c.seed(hr, lr)
    out = c.correct(lr + 0.10)
    assert out is not None
    assert tuple(out.shape) == tuple(hr.shape)
    delta = float((out - hr).mean())
    assert 0.095 <= delta <= 0.14, (scale, delta)
    assert c.applied == 1 and c.refused == 0


@pytest.mark.parametrize("scale", [2, 3, 4])
def test_an_unchanged_frame_is_not_modified_at_any_integer_scale(scale):
    c = ReferenceFrameCorrector()
    hr, lr = scaled_pair(scale)
    c.seed(hr, lr)
    out = c.correct(lr.clone())
    assert out is not None
    assert torch.allclose(out, hr, atol=1e-6)


def test_a_non_integer_factor_refuses():
    """LR 8x8 with HR 12x12 is 1.5x: one nearest upsample cannot express it."""
    c = ReferenceFrameCorrector()
    hr = torch.full((1, 3, 12, 12), 0.5)
    lr = torch.full((1, 3, 8, 8), 0.5)
    c.seed(hr, lr)
    assert c.correct(lr.clone()) is None
    assert c.refused == 1


def test_a_mismatched_aspect_refuses():
    """LR 8x8 with HR 16x12 is a different factor per axis (anamorphic): refused, not mixed."""
    c = ReferenceFrameCorrector()
    hr = torch.full((1, 3, 16, 12), 0.5)
    lr = torch.full((1, 3, 8, 8), 0.5)
    c.seed(hr, lr)
    assert c.correct(lr.clone()) is None
    assert c.refused == 1


# -- packed pipe payloads (int8 tail yuv420p / yuv420p10le) -----------------------------

def _pack_payload(torch, rgb, bits):
    from src.pytorch.torch_utils import TorchUtils
    utils = TorchUtils.__new__(TorchUtils)
    utils.sync_all_streams = lambda: None
    arr = utils.tensor_to_yuv420p10(rgb) if bits == 10 else utils.tensor_to_yuv420p(rgb)
    return torch.from_numpy(arr).to(torch.uint16 if bits == 10 else torch.uint8)


@pytest.mark.parametrize("bits", [8, 10])
def test_a_payload_pair_seeds_and_an_unchanged_frame_round_trips(bits):
    torch = pytest.importorskip("torch")
    c = ReferenceFrameCorrector()
    lr = torch.rand(1, 3, 8, 8)
    payload = _pack_payload(torch, torch.rand(1, 3, 16, 16), bits)
    assert c.seed(payload, lr) is True
    assert c._payload_bits == bits
    out = c.correct(lr.clone())
    assert out is not None and out.shape == payload.shape and out.dtype == payload.dtype
    assert torch.equal(out, payload), "zero residual must not perturb a packed payload"
    assert c.applied == 1 and c.refused == 0


@pytest.mark.parametrize("bits,scale", [(8, 219.0), (10, 876.0)])
def test_a_flat_shift_moves_the_payload_y_codes_at_the_limited_range_scale(bits, scale):
    torch = pytest.importorskip("torch")
    c = ReferenceFrameCorrector()
    lr = torch.full((1, 3, 8, 8), 0.5)
    payload = _pack_payload(torch, torch.full((1, 3, 16, 16), 0.5), bits)
    c.seed(payload, lr)
    out = c.correct(lr + 0.10)
    assert out is not None
    n = 8 * 8
    delta = float((out[: 4 * n].float() - payload[: 4 * n].float()).mean())
    assert 0.095 * scale <= delta <= 0.14 * scale, (bits, delta)


def test_the_payload_corrector_uses_the_matrix_it_was_told():
    torch = pytest.importorskip("torch")
    lr = torch.zeros(1, 3, 8, 8)
    payload = _pack_payload(torch, torch.zeros(1, 3, 16, 16), 10)
    results = {}
    for matrix in ("bt709", "bt2020"):
        c = ReferenceFrameCorrector()
        c.payload_matrix = matrix
        c.seed(payload, lr)
        shifted = lr.clone()
        shifted[:, 0] = 0.1                      # red-only shift: Y gain differs by matrix
        out = c.correct(shifted)
        n = 8 * 8
        results[matrix] = float(out[: 4 * n].float().mean())
    assert results["bt2020"] > results["bt709"], results


def test_a_payload_pair_with_the_wrong_sample_count_is_refused():
    torch = pytest.importorskip("torch")
    c = ReferenceFrameCorrector()
    lr = torch.zeros(1, 3, 8, 8)
    bad = torch.zeros(6 * 8 * 8 - 1, dtype=torch.uint16)
    assert c.seed(bad, lr) is False
    assert c._hr is None and c._payload_bits == 0
