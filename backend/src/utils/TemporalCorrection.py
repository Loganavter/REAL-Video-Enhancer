"""The correction that makes a reused frame usable: frequency split, recursive base.

The gate decides *whether* a frame can be served from the cache; without a correction the output is the reference's
picture verbatim, which loses the parts of the frame that changed (37 of 130 reuses over the 0.1% bar on the 1040 s
calibration cut). The measured fix is algebraic, not geometric:

    r      = LR_t - LR_{t-1}
    r_lf   = box5(r)                       the tone / displacement part, added at gain 1
    r_hf   = r - r_lf                      the grain part, added at gain alpha on flat static blocks
    out    = out_{t-1} + nearest_s(r_lf + alpha_g * r_hf)

Recursive (`out_{t-1}` is the previous EMITTED frame, not the cached model output) so a chain of reuses does not
jump k frames back. Measured in `harness/docs/wsp/verified/reuse-decision-statistic.txt`: per channel, alpha 1.35 with the
mask, 0/130 over the bar at texture 1.001 on the calibration clip and 3/124 at 1.021 on the held-out one, for
2.428 ms per reused frame on this GPU (`harness/scripts/reuse_correction_cost.py`).

Measured 2026-12-25 on the clean-digital reuse corpus (`clip_d`, 2x fp16 models): alpha 1.35 amplified the LR
codec noise in flat blocks more than a fresh model output followed it, pushing static coarse reuses over the 0.1%
bar; alpha 1.0 brought those static reuses back under it (the remaining full-clip pixel-scale excess is
dust-sized animated grain, with coarse-scale damage 0.000%). The alignment warp also sampled the
fp16-normalized grid, which quantises subpixel positions to ~0.47 HR pixels at 4K; it now runs in float32 and casts
the result back to the frame dtype.

The scale `s` is read from the seeded pair, not assumed. 2x was the measured configuration, but 4x is the common
model scale, and a corrector that only accepted `hr == 2*lr` refused exactly the configuration most users run: the
gate would reuse a frame and emit the cached picture verbatim, which is the damage this file exists to remove.
Nothing in the frequency split depends on the scale until the residual is upsampled, so only that step uses `s`;
`s == 2` must stay bit-identical to the numbers above.

Not covered: non-integer scales (1.5x) and anamorphic pairs whose horizontal and vertical factors differ are
refused, so those renders keep the verbatim fallback. The algebra at 3x/4x is pinned by the unit tests only; no
render has been measured at those scales.

The seeded pair is an IMAGE pair, and :meth:`ReferenceFrameCorrector.seed` now checks that before storing it. The
int8 tail can hand back the pipe payload itself (a flat 1-D uint8 yuv420p buffer, ``RVE_TAIL_YUV``); seeding that
as the HR picture made ``align()``/``correct()`` index ``shape[-2]`` on a 1-D tensor - one ``tuple index out of
range`` per reused frame, swallowed by the caller, so the reuse counter climbed while every reuse on the 8-bit
int8 path emitted the cached picture verbatim (2026-12-09). A pair that is not an image pair is refused as ONE
event with one log line, not as one exception per frame.

Two alternatives are measured and refused, so they are not implemented here. Warping the cached frame by a motion
field: the codec's own vectors reference a picture that is not the one the gate holds, and a DIS flow from the held
frame fails on the same frames (`harness/docs/wsp/verified/reuse-mv-reference.txt`). Clamping the result into the local
colour range: it does not move the failures and costs 35x on frames that pass
(`projects/rve/docs/notes/PRIOR-ART-reuse-detail-2026-11-20.md`).

What IS here, and is a different object from those two: :meth:`ReferenceFrameCorrector.align`, a single translation
supplied by the gate itself (the scan's wobble, measured by the coarse statistic's registration). A motion *field*
has to be right everywhere or it ghosts; one translation measured on the frame the gate holds is either right or it
is not, and it is only used when the gate already decided the two frames carry the same drawing.

The failure this correction does NOT fix, and which is why the gate refuses dense moving line art on its own:
doubled line art at 171-189 levels, 8 of 8 reuses on a segment where the picture moves everywhere
(`harness/docs/wsp/verified/reuse-motion-content.txt`).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .util import log

#: Luma coefficients for the payload correction (kept in sync with `pytorch/torch_utils.py::_LUMA_MATRICES`).
_YUV_MATRICES = {
    "bt709": (0.2126, 0.7152, 0.0722),
    "bt2020": (0.2627, 0.6780, 0.0593),
}


def _payload_bits(tensor) -> int:
    """8/10 for a 1-D uint8/uint16 payload tensor, 0 for an image (or a shape-only stand-in)."""
    dtype = getattr(tensor, "dtype", None)
    if dtype is None:
        return 0
    uint8 = getattr(torch, "uint8", None)
    uint16 = getattr(torch, "uint16", None)
    if uint8 is not None and dtype == uint8:
        return 8
    if uint16 is not None and dtype == uint16:
        return 10
    return 0


class ReferenceFrameCorrector:
    """Stateful: keeps the previous emitted frame and its LR frame, both on the GPU.

    `seed()` is called after every frame that ran the model; `correct()` after every frame the gate reuses. Both
    take the tensors the upscyler already has, so no extra host round trip is involved.
    """

    def __init__(self, alpha: float = 1.0, blur: int = 5,
                 mask_tau: float = 3.0, mask_grad: float = 5.0) -> None:
        self.alpha = float(alpha)
        self.blur = int(blur) if int(blur) % 2 == 1 else int(blur) + 1
        # thresholds are given in 8-bit levels and converted to the tensor's 0..1 scale
        self.mask_tau = float(mask_tau) / 255.0
        self.mask_grad = float(mask_grad) / 255.0
        self._lr = None
        self._hr = None
        #: 8/10 when `_hr` is a packed yuv420p / yuv420p10le pipe payload, 0 for an RGB image pair.
        self._payload_bits = 0
        #: Luma matrix the tail used for a packed 10-bit payload (set by the renderer before seed()).
        self.payload_matrix = "bt709"
        #: One line for the first refusal of a pair, then silence: a per-frame exception is what this
        #: replaces, so a per-frame log line would be the same defect with a different name.
        self._refusal_logged = False
        self.applied = 0
        self.aligned = 0
        self.refused = 0

    # -- state ---------------------------------------------------------------------------
    def reset(self) -> None:
        self._lr = None
        self._hr = None
        self._payload_bits = 0
        self._refusal_logged = False

    def seed(self, hr_tensor: torch.Tensor, lr_tensor: torch.Tensor) -> bool:
        """After a frame that ran the model: this pair becomes the next reuse's base.

        The pair must be an IMAGE pair - two channels-first 4-D tensors, ``hr`` a whole multiple of ``lr`` on both
        spatial axes. Returns False when it is not, having dropped the base and said why exactly once. The int8
        tail's packed yuv420p payload is a flat 1-D uint8 buffer, and that is the shape this rejects: it used to
        be stored as the HR picture, after which every reuse raised ``tuple index out of range`` and emitted the
        cached frame verbatim while the reuse counter kept climbing.
        """
        bits = _payload_bits(hr_tensor)
        problem = (self._payload_pair_problem(hr_tensor, lr_tensor, bits) if bits
                   else self._image_pair_problem(hr_tensor, lr_tensor))
        if problem is not None:
            self._refuse(problem)
            return False
        self._hr = hr_tensor
        self._lr = lr_tensor
        self._payload_bits = bits
        return True

    @staticmethod
    def _payload_pair_problem(hr_tensor, lr_tensor, bits: int) -> str | None:
        """Why a packed yuv420p[10le] HR payload is not a 2x pair for `lr`, or None when it is."""
        lr_shape = tuple(getattr(lr_tensor, "shape", ()) or ())
        if len(lr_shape) != 4:
            return f"lr is {len(lr_shape)}-D {lr_shape}, not a channels-first image (1, C, H, W)"
        if lr_shape[0] != 1 or lr_shape[1] != 3:
            return f"lr {lr_shape} is not one 3-channel frame (1, 3, H, W)"
        if min(lr_shape[2], lr_shape[3]) <= 0:
            return f"lr {lr_shape} has an empty spatial axis"
        expected = 6 * int(lr_shape[2]) * int(lr_shape[3])
        try:
            numel = int(hr_tensor.numel())
        except Exception:
            return "hr payload has no numel()"
        if numel != expected:
            name = "yuv420p10le" if bits == 10 else "yuv420p"
            return (f"hr payload has {numel} samples, but a 2x {name} payload for lr {lr_shape} "
                    f"has {expected}")
        return None

    @staticmethod
    def _image_pair_problem(hr_tensor, lr_tensor) -> str | None:
        """Why this pair cannot be an HR/LR image pair, or None when it can.

        Shape alone: 4-D both (so ``shape[-2]``/``shape[-1]`` are the spatial axes and can be indexed at all),
        the same batch and channel count, `hr` a whole multiple of `lr` on both axes. The scale being an integer
        >= 2 is `correct()`'s own requirement - an anamorphic but divisible pair seeds and is then refused per
        correction without a log line, which is the old behaviour.
        """
        for name, tensor in (("hr", hr_tensor), ("lr", lr_tensor)):
            shape = tuple(getattr(tensor, "shape", ()) or ())
            if len(shape) != 4:
                return f"{name} is {len(shape)}-D {shape}, not a channels-first image (1, C, H, W)"
        hr_shape, lr_shape = tuple(hr_tensor.shape), tuple(lr_tensor.shape)
        if hr_shape[0] != lr_shape[0] or hr_shape[1] != lr_shape[1]:
            return (f"hr {hr_shape} and lr {lr_shape} disagree on batch/channels - the pair is not one "
                    f"picture at two scales")
        if min(lr_shape[2], lr_shape[3]) <= 0:
            return f"lr {lr_shape} has an empty spatial axis"
        if hr_shape[2] % lr_shape[2] or hr_shape[3] % lr_shape[3]:
            return f"hr {hr_shape} is not a whole multiple of lr {lr_shape} on both spatial axes"
        return None

    def _refuse(self, problem: str) -> None:
        """Drop the base and report the refusal ONCE for this render (the caller then emits verbatim).

        `refused` is not incremented here: it counts corrections that could not be made, and a seed
        refusal simply means the next `correct()` finds no base (which is where that count belongs).
        Keeping the two apart is also what the existing 1.5x / anamorphic tests read: they assert
        `correct() is None` and `refused == 1`, which stays true when the pair is now refused earlier.
        """
        self._hr = None
        self._lr = None
        self._payload_bits = 0
        if not self._refusal_logged:
            self._refusal_logged = True
            log(f"reuse correction: pair refused ({problem}); reuses emit the reference frame verbatim "
                f"for the rest of this render")

    # -- geometry ------------------------------------------------------------------------
    @torch.inference_mode()
    def align(self, dx: float, dy: float) -> bool:
        """Move the base pair by ``(dx, dy)`` LR pixels, so the next residual is not taken across a wobble.

        The gate estimates the scan's translation between the frame it holds and this one; serving the cached
        picture un-moved leaves the drawing where the previous frame put it, which is a visible jump on line art
        (item (b) of the row this was built for). Warping the base - both the HR picture and its LR frame, so the
        residual stays aligned - is what lets a reuse be geometry-neutral. Returns False when the pair cannot be
        scaled to the shift (no base yet, a non-integer scale), in which case the caller keeps the old geometry
        and the reuse is un-moved, which is exactly what it did before this existed.
        """
        if self._hr is None or self._lr is None:
            return False
        if self._payload_bits:
            # A packed payload is warped plane-wise in its own format; the correction path keeps the
            # un-moved geometry rather than converting the payload back to RGB just to shift it.
            return False
        problem = self._image_pair_problem(self._hr, self._lr)
        if problem is not None:
            self._refuse(problem)
            return False
        if abs(dx) + abs(dy) < 1e-4:
            return True
        h, w = int(self._lr.shape[-2]), int(self._lr.shape[-1])
        if h <= 0 or w <= 0:
            return False
        s_h, s_w = self._hr.shape[-2] // h, self._hr.shape[-1] // w
        if s_h != s_w or s_h < 1 or self._hr.shape[-2] != s_h * h or self._hr.shape[-1] != s_w * w:
            self.refused += 1
            return False
        self._hr = self._warp(self._hr, dx * s_h, dy * s_h)
        self._lr = self._warp(self._lr, dx, dy)
        self.aligned += 1
        return True

    def _warp(self, x: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
        """Shift content by ``(dx, dy)`` pixels: one bilinear resample, replicated borders.

        The grid and the sample run in float32 even when the frame is fp16: the normalized coordinates of a 4K
        grid quantise in fp16 by up to ~0.47 px, so a subpixel shift (even 0.001 px, which is above the
        no-warp guard) turned into a visible resampling pattern. The result is cast back to the input dtype.
        """
        h, w = int(x.shape[-2]), int(x.shape[-1])
        ys = torch.arange(h, dtype=torch.float32, device=x.device) - dy
        xs = torch.arange(w, dtype=torch.float32, device=x.device) - dx
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        # grid_sample samples INPUT at these coordinates, so the offsets are subtracted to move the CONTENT
        # by +(dx, dy). Measured on a known shift: with the sign added, the base moved away from the frame.
        # the shift is already in `ys`/`xs`; subtracting it here too moved the picture by twice the estimate
        # (measured: a 3 px align landed the dot 6 px away, and the rendered pair was over-warped)
        grid = torch.stack(((gx / max(1, w - 1)) * 2.0 - 1.0,
                            (gy / max(1, h - 1)) * 2.0 - 1.0), dim=-1).unsqueeze(0)
        out = F.grid_sample(x.float(), grid, mode="bilinear", padding_mode="border",
                            align_corners=True)
        return out.to(x.dtype)

    # -- correction ----------------------------------------------------------------------
    def _correction_field(self, lr_tensor: torch.Tensor, scale: int) -> torch.Tensor:
        """The RGB residual field at HR scale: `nearest_s(lf + (1 + mask*(alpha-1))*hf)`.

        At the default ``alpha == 1.0`` the mask gain is exactly 1.0 for every pixel: ``keep`` is
        0 or 1, ``keep * 0.0 == 0.0``, and multiplying ``hf`` by ``1.0`` is exact in fp16/fp32.
        Skipping ``loc``/``grey``/``grad``/``keep`` and using ``lf + hf`` is therefore bit-identical
        to the masked formula, not a rounding approximation (``r`` itself is *not* substituted for
        ``lf + hf``, because ``r - lf + lf`` does round in fp16).
        """
        r = lr_tensor - self._lr
        pad = self.blur // 2
        lf = F.avg_pool2d(r, self.blur, stride=1, padding=pad)
        hf = r - lf
        if self.alpha == 1.0:
            corr = lf + hf
        else:
            loc = F.avg_pool2d(r.abs(), self.blur, stride=1, padding=pad).mean(dim=1, keepdim=True)
            grey = lr_tensor.mean(dim=1, keepdim=True)
            grad = (grey.diff(dim=2, prepend=grey[:, :, :1]).abs() +
                    grey.diff(dim=3, prepend=grey[:, :, :, :1]).abs())
            keep = ((loc < self.mask_tau) & (grad < self.mask_grad)).to(r.dtype)
            corr = lf + (1.0 + keep * (self.alpha - 1.0)) * hf
        return F.interpolate(corr, scale_factor=scale, mode="nearest")

    @torch.inference_mode()
    def correct(self, lr_tensor: torch.Tensor) -> torch.Tensor | None:
        """Return the corrected frame, or None when no correction can be made (caller emits verbatim).

        The upscale factor comes from the pair's shapes, so 2x, 3x and 4x models all get the correction; a
        non-integer or anamorphic pair cannot be corrected by a single nearest upsample and is refused.
        A packed yuv420p[10le] payload is corrected in its own planes: the RGB residual field is converted
        to Y/Cb/Cr deltas and added to the 10-bit (or 8-bit) codes, so the int8 tail's payload path keeps
        the correction instead of emitting the cached picture verbatim.
        """
        if self._lr is None or self._hr is None:
            self.refused += 1
            return None
        if self._payload_bits:
            return self._correct_payload(lr_tensor)
        problem = self._image_pair_problem(self._hr, self._lr)
        if problem is not None:
            self._refuse(problem)
            return None
        if tuple(lr_tensor.shape) != tuple(self._lr.shape):
            # resolution change, a seek, or a different input path: the pair is not comparable
            self.refused += 1
            return None
        h, w = lr_tensor.shape[-2], lr_tensor.shape[-1]
        if h <= 0 or w <= 0:
            self.refused += 1
            return None
        s_h = self._hr.shape[-2] // h
        s_w = self._hr.shape[-1] // w
        # same factor on both axes (an anamorphic pair needs two different upsamplers, not this one),
        # integer (the floor division must reproduce the shape exactly), and at least 2x
        if s_h != s_w or s_h < 2 or self._hr.shape[-2] != s_h * h or self._hr.shape[-1] != s_w * w:
            self.refused += 1
            return None
        up = self._correction_field(lr_tensor, s_h)
        out = (self._hr + up).clamp_(0.0, 1.0)
        self._hr = out
        self._lr = lr_tensor
        self.applied += 1
        return out

    def _correct_payload(self, lr_tensor: torch.Tensor) -> torch.Tensor | None:
        """Correct a packed yuv420p (uint8) or yuv420p10le (uint16) 2x payload in its own planes."""
        hr = self._hr
        bits = int(self._payload_bits)
        lr_shape = tuple(getattr(lr_tensor, "shape", ()) or ())
        if lr_shape != tuple(self._lr.shape) or len(lr_shape) != 4 or lr_shape[0] != 1 or lr_shape[1] != 3:
            self.refused += 1
            return None
        h, w = int(lr_shape[2]), int(lr_shape[3])
        if h <= 0 or w <= 0:
            self.refused += 1
            return None
        n = h * w
        if int(hr.numel()) != 6 * n:
            self.refused += 1
            return None
        up = self._correction_field(lr_tensor, 2)
        x = up.float()
        r_, g_, b_ = x[:, 0], x[:, 1], x[:, 2]
        kr, kg, kb = _YUV_MATRICES.get(str(self.payload_matrix or "bt709").lower(),
                                       _YUV_MATRICES["bt709"])
        dy = kr * r_ + kg * g_ + kb * b_
        du = (b_ - dy) * (0.5 / (1.0 - kb))
        dv = (r_ - dy) * (0.5 / (1.0 - kr))
        du_c = F.avg_pool2d(du.unsqueeze(1), 2)[:, 0]
        dv_c = F.avg_pool2d(dv.unsqueeze(1), 2)[:, 0]
        if bits == 8:
            sy, ly, hy = 219.0, 16.0, 235.0
            sc, lc, hc = 224.0, 16.0, 240.0
        else:
            sy, ly, hy = 876.0, 64.0, 940.0
            sc, lc, hc = 896.0, 64.0, 960.0
        y_plane = hr[: 4 * n].view(2 * h, 2 * w).float()
        u_plane = hr[4 * n: 5 * n].view(h, w).float()
        v_plane = hr[5 * n:].view(h, w).float()
        y_out = (y_plane + dy[0] * sy).round().clamp(ly, hy)
        u_out = (u_plane + du_c[0] * sc).round().clamp(lc, hc)
        v_out = (v_plane + dv_c[0] * sc).round().clamp(lc, hc)
        out = torch.cat((y_out.reshape(-1), u_out.reshape(-1), v_out.reshape(-1))).to(hr.dtype)
        self._hr = out
        self._lr = lr_tensor
        self.applied += 1
        return out
