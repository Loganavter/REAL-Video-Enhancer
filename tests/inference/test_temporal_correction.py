"""The reuse correction, unit-tested on tiny tensors: zero change means zero correction, and the
low-frequency part is passed at unit gain.

The numbers the shipped correction is held to are in harness/docs/wsp/verified/reuse-decision-statistic.txt; these tests
only pin the algebra, because a correction that silently adds the wrong term is indistinguishable from a good one
until a frame is rendered.
"""
import pytest

torch = pytest.importorskip("torch")

from backend.rve_backend.utils.TemporalCorrection import ReferenceFrameCorrector


def pair(h=16, w=16, value=0.5, dtype=torch.float32):
    lr = torch.full((1, 3, h, w), value, dtype=dtype)
    hr = torch.full((1, 3, 2 * h, 2 * w), value, dtype=dtype)
    return hr, lr


def test_no_correction_without_a_seeded_pair():
    c = ReferenceFrameCorrector()
    _, lr = pair()
    assert c.correct(lr) is None
    assert c.refused == 1


def test_default_alpha_is_unit_gain_on_flat_blocks():
    """alpha > 1 amplified LR codec noise in clean-digital static reuses past the bar (measured 2026-12-25)."""
    assert ReferenceFrameCorrector().alpha == 1.0


def test_warp_runs_in_float32_and_keeps_the_frame_dtype():
    """A 4K fp16 normalized grid quantises coordinates by up to ~0.47 px; the shared grid must stay fp32."""
    import torch.nn.functional as F
    h, w = 2, 2048
    x = torch.zeros(1, 1, h, w, dtype=torch.float16)
    x[..., ::2] = 1.0
    ys = torch.arange(h, dtype=torch.float32) - 0.0
    xs = torch.arange(w, dtype=torch.float32) - 0.001
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack(((gx / (w - 1)) * 2.0 - 1.0, (gy / (h - 1)) * 2.0 - 1.0),
                       dim=-1).unsqueeze(0)
    expected = F.grid_sample(x.float(), grid, mode="bilinear", padding_mode="border",
                             align_corners=True).to(torch.float16)
    out = ReferenceFrameCorrector()._warp(x, 0.001, 0.0)
    assert out.dtype == torch.float16
    assert torch.equal(out, expected)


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

def _pack_payload(torch, rgb, bits, matrix="bt709"):
    from backend.rve_backend.pytorch.torch_utils import TorchUtils
    utils = TorchUtils.__new__(TorchUtils)
    utils.sync_all_streams = lambda: None
    arr = (utils.tensor_to_yuv420p10(rgb, matrix=matrix) if bits == 10
           else utils.tensor_to_yuv420p(rgb, matrix=matrix))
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


@pytest.mark.parametrize("bits", [8, 10])
@pytest.mark.parametrize("canonical,alias", [
    ("bt709", "BT.709"),
    ("bt601", "smpte170m"),
    ("bt601", "bt470bg"),
    ("bt601", "BT.601"),
    ("bt2020", "bt2020nc"),
    ("bt2020", "bt2020c"),
    ("bt2020", "BT.2020-NC"),
])
def test_payload_encode_and_correction_round_trip_for_matrix_aliases(bits, canonical, alias):
    torch = pytest.importorskip("torch")
    rgb = torch.zeros(1, 3, 16, 16)
    rgb[:, 0] = 0.8
    rgb[:, 1] = 0.2
    rgb[:, 2] = 0.1
    canonical_payload = _pack_payload(torch, rgb, bits, matrix=canonical)
    alias_payload = _pack_payload(torch, rgb, bits, matrix=alias)
    assert torch.equal(alias_payload, canonical_payload), "encoder must canonicalise aliases identically"

    lr = torch.zeros(1, 3, 8, 8)
    shifted = lr.clone()
    shifted[:, 0] = 0.2
    shifted[:, 1] = 0.1
    shifted[:, 2] = 0.05
    outputs = {}
    for matrix in (canonical, alias):
        c = ReferenceFrameCorrector()
        c.payload_matrix = matrix
        assert c.seed(alias_payload.clone(), lr.clone()) is True
        out = c.correct(shifted.clone())
        assert out is not None
        outputs[matrix] = out
    assert torch.equal(outputs[alias], outputs[canonical])

    unchanged = ReferenceFrameCorrector()
    unchanged.payload_matrix = alias
    assert unchanged.seed(alias_payload.clone(), lr.clone()) is True
    out = unchanged.correct(lr.clone())
    assert out is not None and torch.equal(out, alias_payload)


@pytest.mark.parametrize("bits", [8, 10])
@pytest.mark.parametrize("name", [None, "", "   ", "unknown", "darwin", "rgb", "smpte240m", "ictcp"])
def test_unknown_or_absent_payload_matrix_falls_back_to_bt709(bits, name):
    torch = pytest.importorskip("torch")
    lr = torch.zeros(1, 3, 8, 8)
    shifted = lr.clone()
    shifted[:, 0] = 0.1
    payload = _pack_payload(torch, torch.zeros(1, 3, 16, 16), bits, matrix="bt709")
    outputs = {}
    for matrix in ("bt709", name):
        c = ReferenceFrameCorrector()
        c.payload_matrix = matrix
        assert c.seed(payload.clone(), lr.clone()) is True
        out = c.correct(shifted.clone())
        assert out is not None
        outputs[matrix] = out
    assert torch.equal(outputs[name], outputs["bt709"])


def test_the_payload_corrector_uses_bt601_aliases_and_distinguishes_the_three_matrices():
    torch = pytest.importorskip("torch")
    lr = torch.zeros(1, 3, 8, 8)
    shifted = lr.clone()
    shifted[:, 0] = 0.3
    shifted[:, 1] = 0.2
    shifted[:, 2] = 0.1
    payload = _pack_payload(torch, torch.zeros(1, 3, 16, 16), 10, matrix="bt601")
    results = {}
    for matrix in ("bt709", "bt601", "bt2020"):
        c = ReferenceFrameCorrector()
        c.payload_matrix = matrix
        assert c.seed(payload.clone(), lr.clone()) is True
        out = c.correct(shifted.clone())
        assert out is not None
        n = 8 * 8
        results[matrix] = float(out[: 4 * n].float().mean())
    assert abs(results["bt709"] - results["bt601"]) > 0.1, results
    assert abs(results["bt709"] - results["bt2020"]) > 0.1, results
    assert abs(results["bt601"] - results["bt2020"]) > 0.1, results


def test_a_payload_pair_with_the_wrong_sample_count_is_refused():
    torch = pytest.importorskip("torch")
    c = ReferenceFrameCorrector()
    lr = torch.zeros(1, 3, 8, 8)
    bad = torch.zeros(6 * 8 * 8 - 1, dtype=torch.uint16)
    assert c.seed(bad, lr) is False
    assert c._hr is None and c._payload_bits == 0


# -- W4/E1 hygiene: alpha == 1.0 mask skip is bit-exact ----------------------------------

class _LegacyMaskCorrector(ReferenceFrameCorrector):
    """The pre-hygiene correction field, kept only as a parity oracle in this test."""

    def _correction_field(self, lr_tensor, scale):
        import torch.nn.functional as F
        r = lr_tensor - self._lr
        pad = self.blur // 2
        lf = F.avg_pool2d(r, self.blur, stride=1, padding=pad)
        hf = r - lf
        loc = F.avg_pool2d(r.abs(), self.blur, stride=1, padding=pad).mean(dim=1, keepdim=True)
        grey = lr_tensor.mean(dim=1, keepdim=True)
        grad = (grey.diff(dim=2, prepend=grey[:, :, :1]).abs() +
                grey.diff(dim=3, prepend=grey[:, :, :, :1]).abs())
        keep = ((loc < self.mask_tau) & (grad < self.mask_grad)).to(r.dtype)
        corr = lf + (1.0 + keep * (self.alpha - 1.0)) * hf
        return F.interpolate(corr, scale_factor=scale, mode="nearest")


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_alpha_one_mask_skip_is_bit_exact(dtype):
    """The skipped mask multiplies hf by exactly 1.0, so lf + hf matches the legacy field bit for bit."""
    import torch.nn.functional as F
    gen = torch.Generator().manual_seed(20261225)
    lr_base = torch.rand((1, 3, 16, 24), generator=gen, dtype=torch.float32).to(dtype)
    noise = torch.randn((1, 3, 16, 24), generator=gen, dtype=torch.float32) * 0.04
    lr_cur = (lr_base + noise).clamp(0.0, 1.0).to(dtype)

    fast = ReferenceFrameCorrector(alpha=1.0)
    fast._lr = lr_base
    r = lr_cur - lr_base
    pad = fast.blur // 2
    lf = F.avg_pool2d(r, fast.blur, stride=1, padding=pad)
    hf = r - lf
    loc = F.avg_pool2d(r.abs(), fast.blur, stride=1, padding=pad).mean(dim=1, keepdim=True)
    grey = lr_cur.mean(dim=1, keepdim=True)
    grad = (grey.diff(dim=2, prepend=grey[:, :, :1]).abs() +
            grey.diff(dim=3, prepend=grey[:, :, :, :1]).abs())
    keep = ((loc < fast.mask_tau) & (grad < fast.mask_grad)).to(r.dtype)
    legacy_corr = F.interpolate(lf + (1.0 + keep * (fast.alpha - 1.0)) * hf,
                                scale_factor=2, mode="nearest")
    assert torch.equal(fast._correction_field(lr_cur, 2), legacy_corr)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_alpha_one_correct_and_payload_recursion_is_bit_exact(dtype):
    """End-to-end correct() (RGB and packed payload) matches the legacy masked path exactly."""
    gen = torch.Generator().manual_seed(31)
    lr0 = torch.rand((1, 3, 8, 12), generator=gen, dtype=torch.float32).to(dtype)
    hr0 = lr0.repeat_interleave(2, 2).repeat_interleave(2, 3)
    frames = [(lr0 + torch.randn((1, 3, 8, 12), generator=gen, dtype=torch.float32) * 0.03)
              .clamp(0.0, 1.0).to(dtype) for _ in range(4)]

    fast, legacy = ReferenceFrameCorrector(), _LegacyMaskCorrector()
    assert fast.seed(hr0, lr0) and legacy.seed(hr0, lr0)
    for frame in frames:
        out_fast, out_legacy = fast.correct(frame), legacy.correct(frame)
        assert torch.equal(out_fast, out_legacy)
        assert out_fast.dtype == dtype

    # packed 8-bit payload path shares the same correction field
    payload = _pack_payload(torch, torch.rand((1, 3, 16, 24), generator=gen), 8)
    fast_p, legacy_p = ReferenceFrameCorrector(), _LegacyMaskCorrector()
    assert fast_p.seed(payload, lr0) and legacy_p.seed(payload, lr0)
    for frame in frames:
        out_fast, out_legacy = fast_p.correct(frame), legacy_p.correct(frame)
        assert torch.equal(out_fast, out_legacy)
        assert out_fast.dtype == payload.dtype
