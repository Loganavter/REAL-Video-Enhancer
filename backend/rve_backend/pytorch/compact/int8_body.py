"""The model's body in int8, head and tail left in fp16 - a drop-in inference helper.

The body is the sixteen 64-channel convolutions between the head and the tail; everything else about the
picture is unchanged, which is why this can be swapped in behind the probe's verdict without touching the
tail, the upsampler or the residual.

Built once per render from the model's own weights plus one calibration frame, then called per frame:

    out = model.upsampler(tail_conv(self(x))) + interpolate(x, scale, nearest)

with `self(x)` being clamp -> head conv + PReLU -> sixteen int8 hops -> dequantise to fp16.

Two things this deliberately does NOT claim:

* it is only correct for a Compact architecture with 64 body channels and 18 convs. The channel count is a
  `tl.constexpr` in the kernel, so a 48-channel model cannot use it at all - the coverage boundary measured in
  the plan's stage 5;
* it does not calibrate on spread frames yet. The grids come from the first activation it sees, which is what
  the render can supply without decoding ahead; the plan's better calibration (spread frames plus deliberately
  bright ones) is a later step, and the probe has already decided the video is admissible before this runs.

The measurement that justifies the swap, on the built pipeline against the app's own fp16 TensorRT engine in
one session with NVENC alongside: 1.489x idle, 1.505x under the encoder, image agreement 0.00004% of pixels.
"""
from __future__ import annotations

import os

import torch

from .int8_kernels import (body_prologue_kernel, dequantise_nhwc, dequantise_nhwc_to_nchw,
                          head_int8_kernel, quantise_nchw_to_nhwc, quantise_nchw_to_nhwc_prelu,
                          hop_padded_kernel, quantise_nhwc, quantise_nhwc_prelu, tail_int8_kernel,
                          tail_int8_shuffle_kernel, tail_int8_yuv_kernel, tail_int8_yuv10_kernel)
from ...utils.LogPolicy import debug_enabled

__all__ = ["Int8Body", "smooth_scales", "is_smooth_noop", "yuv10_luma_coefficients"]


def yuv10_luma_coefficients(matrix: str | None) -> tuple[float, float, float]:
    """Resolve ``matrix`` to ``(KR, KG, KB)`` for the 10-bit tail colour conversion.

    Shares `utils.YuvMatrices` with the fp16 packers: aliases `bt601`/`smpte170m`/`bt470bg` map to bt601,
    `bt2020nc`/`bt2020c` to bt2020, and an absent, unknown or unsupported name uses the documented bt709
    default (never silently guesses another matrix). bt709/bt2020 keep the same coefficients as the
    previous two-key `_YUV10_MATRICES` lookup, so their arithmetic stays unchanged.
    """
    from ...utils.YuvMatrices import luma_coefficients, normalize_matrix

    key = normalize_matrix(matrix) or "bt709"
    return luma_coefficients(key)


class _NoEvent:
    """A null CUDA event: keeps one code path when instrumentation is switched off.

    `elapsed_time` on the previous frame's pair is a real cost: it BLOCKS until that pair has completed,
    which serialises the frame with the one before it. That is fine for a diagnostic and wrong for a
    measurement of what the render costs, so RVE_INT8_NO_EVENTS=1 replaces every event with this.
    """

    def record(self):
        pass

    def elapsed_time(self, _other):
        return 0.0

SHIFT = 20
# First-frame gross-error gate, in percent of pixels >8 levels against the fp16 model. NOT the project's
# acceptance bar (0.1%, a worst-frame-of-a-sample statistic): see certify() for the observed separation.
FIRST_FRAME_SANITY = 1.0

BLOCK_M = 128   # the rolled loop prefers a wider block: 2.198 ms against 2.919 at BM 64
WARPS = 4
QB = 256      # the conversions are register-bound: 1024 measured 2.3 ms against 1.57 at 256


def calib_crops(x, count: int = 4, size: int = 256):
    """Deterministic crops of one frame, batched, for calibration.

    The grids are per-channel MAXIMA, so the question a crop calibration asks is whether a maximum over 32x fewer
    pixels under-covers the range. Measured on 2026-11-18 (`int8-calibration-crops.txt`): 96 crops of 256x256
    calibrate in 0.45 s against 7.09 s for 24 full frames - 15.7x - and the worst held-out share got BETTER
    (0.01881% against 0.02256%). The crops sit at the four quadrant centres, which is deterministic, so two runs
    of the same clip produce the same grids and the calibration cache key stays honest.

    `count=0` returns the frame untouched, i.e. the shipped path before this was wired.
    """
    if count <= 0:
        return x
    h, w = x.shape[-2], x.shape[-1]
    size = min(size, h, w)
    ys = [max(0, (h - size) // 4), (h - size) // 2, h - size]
    xs = [max(0, (w - size) // 4), (w - size) // 2, w - size]
    picks = [(ys[i], xs[j]) for i in range(2) for j in range(2)][:count]
    if len(picks) < count:                       # small frames: tile the same crops
        picks = (picks * count)[:count]
    return torch.cat([x[..., y:y + size, xx:xx + size] for y, xx in picks], dim=0)


class Int8Body:
    """Head (fp16) -> sixteen int8 hops (Triton) -> tail (fp16)."""

    def __init__(self, model, feat: int | None = None, block_m: int = BLOCK_M, warps: int = WARPS):
        convs = [m for m in model.body if isinstance(m, torch.nn.Conv2d)]
        prels = [m for m in model.body if isinstance(m, torch.nn.PReLU)]
        # THE HEAD IS NOT ALWAYS A Conv2d. The app widens body[0] to 8 input channels and wraps it in
        # PadInputConv so the engine can fuse it with its PReLU (log: "3 -> 8, zeros, padded inside the
        # head"), and PadInputConv is not a Conv2d - so it is absent from this list and convs[0] is the
        # SECOND convolution. Building from convs[0] fed a 64-channel conv a 3-channel tensor and failed
        # with 'expected input[1,3,1080,1920] to have 64 channels'.
        head = list(model.body)[0]
        rest = convs if isinstance(head, torch.nn.Conv2d) else convs
        if not isinstance(head, torch.nn.Conv2d):
            rest = convs                      # head wrapped: the list holds the 16 inner convs + the tail
        else:
            rest = convs[1:]                  # head is a Conv2d: drop it
        # THE HOP COUNT IS DATA, NOT 16. The loop, the halo buffers and the requant chain are all driven by
        # `len(self._launches)`; the only thing that used to assume sixteen was this check. A model with nine
        # inner convs (SuperUltraCompact) or seventeen (the Archivist denoisers) needs no new kernel - it needs
        # this check to read the model instead of a constant (row rve-hop-count-general-2026-11-20).
        # Two is the floor, not one: with a single inner conv the first and last hop are the same launch, and
        # the zero-halo scheme assumes the last hop writes the PLAIN buffer the tail reads.
        if len(rest) < 3 or len(prels) != len(rest):
            raise ValueError(f"int8 body expects n inner convs plus a tail (n+1 Conv2d and n+1 PReLU, n>=2); "
                             f"this model has {len(rest)} convs and {len(prels)} PReLUs")
        # THE WIDTH COMES FROM THE MODEL unless the caller pins it. Every kernel takes C as a `tl.constexpr`,
        # so a 48-channel body is a recompile, not a rewrite - but the tile tuning (BLOCK_M, warps) was measured
        # at 64, so a native width has to be re-tuned before it is trusted (row rve-body-native-width).
        width = int(rest[0].out_channels)
        feat = width if feat is None else int(feat)
        if width != feat:
            raise ValueError(f"int8 body was asked for {feat} channels; this model has {width}")
        # The int8 dot needs K (= C) to be a multiple of 16 for the tensor-core tile AND `tl.arange` needs a
        # power of two, so any width is padded up to the next power of two (48 -> 64, 24 -> 32). The cost is the
        # pad ratio; a width that is already a power of two pays nothing.
        if feat < 8:
            raise ValueError(f"int8 body needs at least 8 channels; this model has {feat}")
        self.model = model
        self.head_conv, self.inner, self.tail_conv = head, rest[:-1], rest[-1]
        self.head_prelu = prels[0]
        self.inner_prelus = prels[1:]
        self.scale = int(getattr(model, "upscale", 2))
        self.feat, self.block_m, self.warps = feat, block_m, warps
        # `tl.arange` needs a POWER OF TWO, so a width like 48 or 24 is padded up (48 -> 64, 24 -> 32) with
        # zero weights and neutral scales: the padding channels carry 0 through every hop and the tail reads
        # only the first `cout`. The cost is the pad ratio - 1.33x work for 48 and for 24 - which is why a
        # power-of-two width (32, 64) is the cheap case and 48 is not (row rve-body-native-width).
        self.cpad = 1 << (int(feat) - 1).bit_length() if int(feat) > 1 else 16
        # THE GRID MODE, resolved ONCE here so a start-up pick can change it and rebuild - `_build` reads
        # `self.grid_k` and `self.per_tensor`, it does not re-read the environment (that bug made the first
        # pick score every candidate identically: `_build` reset K from the env on each call).
        _pc_env = os.environ.get("RVE_INT8_PER_CHANNEL") == "1"
        _k_env = os.environ.get("RVE_INT8_GRID_K")
        # STILL OFF BY DEFAULT (measured 2026-11-20): `=auto` costs 1.4 s of start-up end to end and 16 of the
        # ladder's 22 models gain nothing from it - K=2 is inside the 0.1% bar on all of them, and the sweep only
        # buys margin for the three near it. What changed is the price when it IS asked for: the winner is no
        # longer rebuilt (that was 1.2 s of a 2.4 s sweep) and skip_below is 0.01, so the models that skip do it
        # after one score. `=2` pins a fixed K, `=0` is the old per-tensor path, a list is per-hop.
        self.grid_auto = str(_k_env or "").lower() in ("auto", "pick")
        # A LIST is a per-hop K (row rve-grid-k-learned, stage b): "2,3,2,..." gives each hop its own floor, which
        # is the offline falsifier for PAMS's learned per-layer scale - if a per-hop choice cannot beat the best
        # single K on the same frames, a learned one will not either, and the training loop never gets written.
        self.grid_k_list = None
        if _k_env and "," in str(_k_env):
            self.grid_k_list = [float(v) for v in str(_k_env).split(",")]
            self.grid_k = self.grid_k_list[0]
        else:
            self.grid_k = float(_k_env) if (_k_env not in (None, "") and not self.grid_auto) else (
                0.0 if _pc_env else 2.0)
        self.per_tensor = (not _pc_env) and self.grid_k <= 0
        # The epilogue's per-element divide can be folded into the incoming rescale: `a = w_scale/out_scale`
        # and `b = bias/out_scale` computed once per channel. Kept behind a knob until it has been timed and
        # its picture measured (row rve-epilogue-divide-2026-11-19) - the rewrite is exact in real arithmetic
        # but not bit-identical in fp32, so it is a different-arithmetic change, not a layout.
        self.fold = int(os.environ.get("RVE_INT8_EPILOGUE_FOLD", "0")); _init_smooth(self)  # opt-in s fold
        # Zero-haloed hop buffers: no bounds mask in the kernel, and every hop writes into the NEXT hop's
        # padded interior, so the halo costs one border zeroing per frame (0.08 ms) instead of a copy per hop.
        # Measured on the 16-hop chain: +0.61 ms/frame net (+2.3%) with identical codes
        # (harness/docs/wsp/verified/int8-hop-halo-chain.txt). RVE_HOP_HALO=0 restores the plain buffers.
        # DEFAULT ON since 2026-11-19: 34.50 -> 33.51 ms/frame (-0.99, -2.9%) in 3 of 3 interleaved rounds, and
        # the render is byte-identical (0 differing pixels on two frames, IDENTITY on the 494-frame pair).
        # Costs 382 MB of buffers (three padded ones); RVE_HOP_HALO=0 restores the plain layout.
        self.hop_halo = str(os.environ.get("RVE_HOP_HALO", "1")).lower() in ("1", "true", "yes")
        # The tail as a seventeenth int8 hop: the dequant pass and the cuDNN fp16 conv become one kernel
        # (row rve-tail-as-int8-hop-2026-11-19). Stage (a) put it at 0.00147% share / peak 13 against the
        # fp16 tail on four held-out frames, stage (b) at 0.974 ms against 4.444; in the app it is
        # 45.87 -> 42.71 ms/frame in 3 of 3 interleaved rounds and the 494-frame pair reads 0.00000%
        # worst share / peak 6. DEFAULT ON since 2026-11-20; RVE_TAIL_INT8=0 restores the cuDNN path.
        # The head as ONE kernel: 3 -> 64 convolution with the bias, the PReLU and the int8 requant in its
        # epilogue. It writes the codes the first hop reads, so the separate quantise pass - and the 265 MB
        # fp16 activation it exists to compress - disappear (row rve-head-quantise-fusion-2026-11-19).
        # DEFAULT ON since 2026-11-20: 44.45 -> 39.18 ms/frame in 3 of 3 interleaved rounds and a 494-frame
        # pair at 0.00018% worst share / peak 13. RVE_HEAD_FUSED=0 restores the cuDNN + quantise path.
        # The app's head may be widened to 8 input channels for the ENGINE's fusion (PadInputConv); the
        # extra channels are zeros, so the first three input channels of its weight are the real 3 -> 64
        # convolution and are what this kernel runs.
        _plain_head = self.head_conv
        if not isinstance(_plain_head, torch.nn.Conv2d) and hasattr(_plain_head, "conv"):
            _plain_head = _plain_head.conv
        self._head_conv_plain = _plain_head if isinstance(_plain_head, torch.nn.Conv2d) else None
        self.head_fused = (str(os.environ.get("RVE_HEAD_FUSED", "1")).lower() in ("1", "true", "yes")
                           and self._head_conv_plain is not None
                           and self._head_conv_plain.in_channels >= 3
                           and self._head_conv_plain.out_channels == feat)
        want_tail_int8 = str(os.environ.get("RVE_TAIL_INT8", "1")).lower() in ("1", "true", "yes")
        self.tail_int8 = bool(want_tail_int8 and self.tail_conv.out_channels <= 16)
        # The tail, the pixel shuffle and the residual in ONE kernel: pixel_shuffle is a permutation and the
        # residual adds one LR pixel to all four subpixels, so the fold is exact and the render IS
        # byte-identical - 0 differing values on the tensor and all 494 frames of the clip identical
        # (row rve-tail-epilogue-shuffle-residual-2026-11-20). DEFAULT ON since 2026-11-20. Needs the int8
        # tail (it is its
        # epilogue) and a plain `nn.PixelShuffle` upsampler of the matching 3*r^2 channel count.
        _up = getattr(model, "upsampler", None)
        _r = int(getattr(_up, "upscale_factor", 0) or 0) if isinstance(_up, torch.nn.PixelShuffle) else 0
        self.tail_shuffle = bool(
            str(os.environ.get("RVE_TAIL_SHUFFLE", "1")).lower() in ("1", "true", "yes")
            and self.tail_int8 and _r == 2 and self.tail_conv.out_channels == 3 * _r * _r)
        self.tail_scale = _r
        # The tail writes the FINAL PIPE PAYLOAD instead of fp16 RGB (row rve-tail-csc-yuv-2026-11-20).
        # PixelShuffle(2) makes 4:2:0 chroma register-local - the 12 tail channels of one input pixel
        # become exactly the 2x2 block the chroma average covers - so the same epilogue can emit 6 bytes
        # per input pixel (12.44 MB) instead of 49.77 MB of fp16 RGB, and the pack becomes a copy instead
        # of YCbCr over 8.3 Mpx. Isolated with the conversion inside each arm: 5.123 -> 0.869 ms.
        # Off by default until the render pair's picture is in: it is a DIFFERENT-ARITHMETIC change (the
        # offline gate put it at max 1 level over the payload), so it is judged on renders, not bytes.
        # ADOPTED 2026-11-20 and default ON: three arms in one session read 52.39 / 33.63 / 31.47 ms
        # (fp16 / RGB-tail / yuv-tail, medians of rounds 2-3) = -2.16 ms and ratio 1.558 -> 1.665, and the
        # 494-frame pair reads 0.00000% worst share / peak 6 levels (int8-tail-csc.txt). The whole saving
        # is in the pack (4.37 -> 2.06); the tail phase is a wash (1.00 -> 1.00).
        # `out_yuv` additionally requires that the pipe really carries yuv420p (set by the upscaler from
        # `yuv8_output`, the same flag that chose the pipe format); RVE_TAIL_YUV=0 restores the RGB tail.
        self.tail_yuv = bool(str(os.environ.get("RVE_TAIL_YUV", "1")).lower() in ("1", "true", "yes")
                             and self.tail_shuffle and self.tail_scale == 2)
        self.out_yuv = self.tail_yuv
        # 10-bit sibling of `out_yuv`: the same epilogue writes planar yuv420p10le (uint16, 12 bytes per
        # input pixel) instead of fp16 RGB, so the 10-bit pipe copies the payload instead of running
        # `tensor_to_yuv420p10` over a 2x larger RGB tensor. The upscaler narrows this to the yuv420p10le
        # pipe (and the avg chroma siting the kernel implements); RVE_TAIL_YUV10=0 restores the RGB tail.
        self.tail_yuv10 = bool(str(os.environ.get("RVE_TAIL_YUV10", "1")).lower() in ("1", "true", "yes")
                               and self.tail_shuffle and self.tail_scale == 2)
        self.out_yuv10 = self.tail_yuv10
        self.yuv10_matrix = "bt709"
        self.yuv8_matrix = "bt709"
        # the padded-width guards belong HERE: they need the two opt-ins' decisions, which are made above
        if self.cpad != int(feat) and not self.head_fused:
            raise ValueError(f"a padded width ({feat} -> {self.cpad}) needs the fused head kernel; this model "
                             f"would take the separate quantise pass, which is not padded")
        if self.cpad != int(feat) and not self.tail_int8:
            raise ValueError(f"a padded width ({feat} -> {self.cpad}) needs the int8 tail: the fp16 dequant "
                             f"pass writes {feat} channels while the hops wrote {self.cpad}")
        if want_tail_int8 and not self.tail_int8:
            import logging as _lg
            _lg.getLogger("RVE").warning(
                "int8 tail request declined: the tail has %d output channels and this kernel pads to 16",
                self.tail_conv.out_channels)
        self._launches = None
        self._grids = None         # (s_act, outs)
        # fp16 for the kernel: an fp32 slope promotes the tile and costs 3x
        self._slope_half = self.head_prelu.weight.detach().half().contiguous()

    # ---- calibration: the per-channel maximum each PReLU produced on the frame it was shown
    def _measure(self, x):
        with torch.no_grad():
            act = torch.nn.functional.prelu(self.head_conv(x), self.head_prelu.weight)
            # .float() on the grids is load-bearing: the model runs in half, so a grid kept in half makes
            # the requant multiplier s_in/s_t * 2^SHIFT overflow half (max 65504) to inf and cast to
            # INT32_MAX. That produces a plausible-looking timing and a 99% wrong picture - it has now
            # caught this lane three times.
            s_act = (act.abs().amax(dim=(0, 2, 3)).float() / 127.0).clamp_min(1e-8)
            outs = []
            for conv, prelu in zip(self.inner, self.inner_prelus):
                act = torch.nn.functional.prelu(conv(act), prelu.weight)
                outs.append((act.abs().amax(dim=(0, 2, 3)).float() / 127.0).clamp_min(1e-8))
        return s_act, outs

    # ---- calibration cache -------------------------------------------------------------------------------
    @staticmethod
    def _cache_key(frames, margin: float, crops: int = 0) -> str:
        """A key that is stable for the same model and the same frames, and cheap to compute.

        Hashing the frames themselves would mean reading 300 MB of tensors; a coarse per-frame fingerprint (a
        32-bin histogram of the luma at 1/16 resolution) is enough to tell clips apart and costs microseconds.
        The model is identified by the digest of its first and last conv weights plus their shapes - the two
        ends of the stack - which is stable across processes and does not depend on a file path.
        """
        import hashlib

        h = hashlib.sha256()
        for f in frames:
            x = f.float()
            small = x[:, :, ::16, ::16]
            hist = torch.histc(small.clamp(0.0, 1.0), bins=32, min=0.0, max=1.0)
            h.update(hist.cpu().numpy().tobytes())
        return h.hexdigest()[:16] + f"-{margin:g}" + (f"-c{crops}" if crops else "")

    def _model_digest(self) -> str:
        import hashlib

        h = hashlib.sha256()
        for conv in (self.head_conv, self.tail_conv):
            w = getattr(conv, "conv", conv).weight.detach().float()
            h.update(str(tuple(w.shape)).encode())
            h.update(w.reshape(-1)[:4096].cpu().numpy().tobytes())
        return h.hexdigest()[:16]

    def _cache_path(self, key: str) -> str:
        """Calibration cache file, or `""` when caching is disabled.

        `RVE_INT8_CALIB_CACHE` is either an explicit directory path (the frontend passes the
        `src/app_paths.py::int8_calib_dir()` result on `--int8_calib_cache`) or a disable token
        (`0`/`off`/empty). No cache root is built here: `src/app_paths.py` owns the default.
        """
        base = str(os.environ.get("RVE_INT8_CALIB_CACHE") or "").strip()
        if base.lower() in ("0", "off", ""):
            return ""
        return os.path.expanduser(os.path.join(base, f"{self._model_digest()}-{key}.pt"))

    def calibrate(self, frames):
        """Take the grids from the SPREAD frames the probe already decoded.

        One frame is not enough: measured on a5_grainy, single-frame grids give a COMPOSITION error of 0.116%
        where sixteen-frame grids give 0.006% - a 20x difference, and the difference between failing and passing a
        0.1% bar. The grids are the element-wise maximum over the frames, so a bright frame raises the ceiling
        instead of the first frame setting it.
        """
        if torch.is_tensor(frames):
            frames = [frames]
        # THE CACHE. The grids are 24 vectors of 64 floats that depend on (model, clip) and nothing else, and
        # measuring them means running the fp16 model over every calibration frame (~200 ms each in eager, 4.8 s
        # for 24). A hit removes all of it. The key is a fingerprint of the frames plus the model's digest, so a
        # different clip or a different model misses by construction; RVE_INT8_CALIB_CACHE=0 disables it.
        _margin = float(os.environ.get("RVE_INT8_GRID_MARGIN", "1.0"))
        # crops are a DIFFERENT population of samples, so they must be a different cache entry: the same frames
        # and the same margin with crops on and off are two calibrations, not one.
        # DEFAULT ON since 2026-11-20: 494-frame pair worst share 0.00005%, 0 frames above the 0.1% bar, and
        # the start-up falls from 33.15 s to 9.79 s. `=0` restores full-frame calibration.
        _crop_n = int(os.environ.get("RVE_INT8_CALIB_CROPS", "4"))
        _path = self._cache_path(self._cache_key(frames, _margin, _crop_n))
        if _path and os.path.exists(_path):
            try:
                blob = torch.load(_path, map_location="cpu", weights_only=True)
                # the cache stores CPU tensors; the body runs wherever its weights are, and a grid on the wrong
                # device does not fail until the first kernel launch (measured: certify raised "Expected all
                # tensors to be on the same device" on the first cached run)
                _dev = getattr(self.head_conv, "conv", self.head_conv).weight.device
                self._grids = (blob["s_act"].to(device=_dev, dtype=torch.float32),
                               [o.to(device=_dev, dtype=torch.float32) for o in blob["outs"]])
                self._calib_frames = list(frames)
                self._launches = None
                import logging as _lgc
                _lgc.getLogger("RVE").warning("int8 calibration: CACHE HIT %s (%d frames not measured)",
                                              os.path.basename(_path), len(frames))
                return self
            except Exception as error:                 # noqa: BLE001 - a broken cache must not cost a render
                import logging as _lgc
                _lgc.getLogger("RVE").warning("int8 calibration: cache unreadable (%s); measuring", error)
        s_act, outs = None, None
        for f in frames:
            s2, o2 = self._measure(calib_crops(f, _crop_n))
            if s_act is None:
                s_act, outs = s2, o2
            else:
                s_act = torch.maximum(s_act, s2)
                outs = [torch.maximum(a, b) for a, b in zip(outs, o2)]
        self._grids = (s_act, outs)
        self._calib_frames = list(frames)
        self._launches = None
        if _path:
            try:
                os.makedirs(os.path.dirname(_path), exist_ok=True)
                torch.save({"s_act": s_act.cpu(), "outs": [o.cpu() for o in outs]}, _path)
            except Exception as error:                 # noqa: BLE001
                import logging as _lgc
                _lgc.getLogger("RVE").warning("int8 calibration: cache not written (%s)", error)
        return self

    @torch.no_grad()
    def _bias_correction(self, max_frames: int = 4) -> list:
        """Empirical bias correction (Nagel et al., ICCV 2019): the mean shift of each channel, per hop.

        Quantisation error is not zero-mean. The BD probe shows the drawn line lifting ~5 levels while the rim
        beside it stays - a signed shift, which is the signature of a biased error rather than noise, and the
        standard remedy is to measure `E[quantised - full precision]` per output channel on calibration data
        and subtract it from that layer's bias. The correction lives in the bias, so it costs nothing at
        inference; this is the one lever that does not eat the speed that int8 exists for.

        The shift is taken at the PRE-activation (before PReLU), because that is where a bias can act.
        """
        import torch.nn.functional as F

        s_act, outs = self._grids
        frames = self._calib_frames[:max_frames]
        shifts = [torch.zeros(self.feat, device=s_act.device) for _ in self.inner]
        for f in frames:
            x = f.clamp(0.0, 1.0)
            # the model is fp16, the correction arithmetic is fp32: cast once, here, or torch refuses the
            # mixed conv ("Input type Half and bias type float") - which is how the first attempt at this
            # correction fell back to fp16 and looked like a perfect result on the render pair.
            fp_pre = self.head_conv(x).float()
            fp = F.prelu(fp_pre, self.head_prelu.weight.float())
            # quantised chain, the kernel's own recipe
            s_t1 = (self._smooth_base_t1 if self._smooth_s is not None else self._s_t1).view(1, -1, 1, 1)
            codes = torch.round(fp / s_t1).clamp(-127, 127)
            for idx, conv in enumerate(self.inner):
                weight = conv.weight.detach().float()
                s_in = self._s_t1 if idx == 0 else outs[idx - 1]
                s_t = float(s_in.max())
                w_sc = weight.abs().amax(dim=(1, 2, 3)) / 127.0
                w_q = torch.round(weight / w_sc.view(-1, 1, 1, 1)).clamp(-127, 127)
                q_pre = F.conv2d(codes.float(), w_q, None, padding=1) * (w_sc * s_t).view(1, -1, 1, 1) \
                    + conv.bias.detach().float().view(1, -1, 1, 1)
                # The bias correction is for the WEIGHT quantisation only (Nagel eq. 25): E[dW x], measured on
                # the SAME input x. Comparing the two chains' outputs instead also counts the input drift that
                # the previous hops already caused, and subtracting that double-corrects - which is what made
                # the first attempt flip the picture to 100% wrong instead of fixing the stroke.
                bias_f = conv.bias.detach().float().view(-1)
                with torch.no_grad():
                    # the kernel reads CODES, i.e. x/s_t, and multiplies by (w_sc * s_t): feeding it the real
                    # x and the same multiplier over-counts by s_t, which is what made the first two attempts
                    # subtract a term several times too large and flip the picture.
                    same_q = F.conv2d((fp.float() / s_t), w_q, None, padding=1) * (w_sc * s_t).view(1, -1, 1, 1) + bias_f.view(1, -1, 1, 1)
                    same_fp = F.conv2d(fp.float(), weight, bias_f, padding=1)
                    shifts[idx] += (same_q - same_fp).mean(dim=(0, 2, 3))
                q_act = F.prelu(q_pre, self.inner_prelus[idx].weight.detach().float())
                s_out = outs[idx].view(1, -1, 1, 1)
                q = torch.floor(q_act / s_out + 0.5).clamp(-127, 127)
                if idx + 1 < len(self.inner):
                    s_next = outs[idx].max()
                    m = torch.round(outs[idx] / s_next * (1 << SHIFT)).float()
                    q = torch.clamp(torch.floor((q * m.view(1, -1, 1, 1) + (1 << (SHIFT - 1))) / (1 << SHIFT)),
                                    -127, 127)
                codes = q
                # advance the full-precision chain by the same layer
                fp_pre = F.conv2d(fp, weight, conv.bias.detach().float().view(-1), padding=1)
                fp = F.prelu(fp_pre, self.inner_prelus[idx].weight.detach().float())
        return [s / max(1, len(frames)) for s in shifts]

    def _build(self):
        from torch.nn.functional import conv2d  # noqa: F401 - documents what the kernel replaces
        import os as _os

        s_act, outs = self._grids
        # 2026-11-18: the hop boundary keeps its PER-CHANNEL grid instead of being collapsed to
        # max(s_in) and repacked with an m multiplier. The simulation isolated this as the lever
        # (harness/docs/wsp/verified/int8-scales-bd.txt: 0.06510% -> 0.00162% on the worst BD frame), and the way
        # to get it in the kernel is to fold s_in per INPUT channel into the weights at build time - the
        # integer dot then needs no multiplier at all (m = 1 << SHIFT, identity). Build-time cost: one
        # requantise of 16 x 64 x 64 x 3 x 3 weights; runtime cost: none.
        # Measured the same day: the change is picture-neutral (the two variants differ by 0.01541% of
        # pixels with zero frames over the bar between them) and marginally worse against the fp16
        # reference (1.03% vs 0.91%), so the SHIPPED path stays per-tensor; this is the opt-in A/B knob.
        # THE GRID CLAMP, DEFAULT K=2 since 2026-11-20 (row rve-perchannel-grid-rule).
        # `s[c] = max(s_in[c], s_t/K)` interpolates between the two grids the lane used to choose between:
        # K=1 is the per-tensor grid reached through the folding path, K->inf is per-channel. The fold cancels
        # exactly for any s[c], so every K costs the same arithmetic - this is a picture axis only.
        # Why K=2 as the default: on 22 models an intermediate K beat BOTH shipped modes on 17 (the other 5 read
        # 0.0000% at every K), and for the production model the 494-frame pair against the fp16 engine reads
        # 0.00125% at K=2 against 0.00353% for the per-tensor default, 0 frames over the bar in both.
        # K=2 is not the optimum for every model (8 prefer K=3/4, by 2.5-7x) - a start-up pick is the next row.
        # RVE_INT8_PER_CHANNEL=1 still means pure per-channel, RVE_INT8_GRID_K=0 means the old per-tensor path.
        # GRID CLAMP (K): `s[c] = max(s_in[c], s_t/K)`. K=1 is the per-tensor grid reached through the
        # per-channel code path (no epilogue multiply), K=inf is per-channel, and intermediate K bounds how
        # far one channel's grid can fall below the layer maximum - so no channel can be crushed by more than
        # K. The fold stays EXACT for any positive s[c]: codes x/s[c], weights w*s[c], and s[c] cancels in
        # the accumulation, so this axis costs nothing in arithmetic and needs no epilogue change.
        # Grid margin. The ink/rim probe (harness/docs/wsp/verified/int8-scales-bd.txt) showed int8 lifting the
        # line by ~+5 levels while the rim stays - the signature the simulation produces only when the
        # quantiser CLIPS. The kernel does not clip on purpose, but its per-tensor grid comes from 24
        # calibration frames, so activations outside that range clamp at +-127. A margin widens the grid
        # and costs resolution; it is the cheapest way to test whether clipping is the mechanism.
        margin = float(_os.environ.get("RVE_INT8_GRID_MARGIN", "1.0"))
        # THE GRID EACH LAYER READS, computed once: the codes a hop writes must be on the NEXT hop's grid,
        # not on its own output scale. In the per-tensor mode those two differ by design (the epilogue's
        # multiplier converts a per-channel s_out into the scalar max), which is exactly why `m` exists; in
        # the per-channel mode they coincide, which is why `m` is the identity there. The clamp mode has to
        # be consistent with the second: its epilogue divides by the next layer's clamped grid.
        s_grids, s_in = [], s_act
        for idx, conv in enumerate(self.inner, start=1):
            s_t = float(s_in.max()) * margin
            if self.per_tensor:
                s_grids.append(s_in.max().expand_as(s_in) * margin)
            elif self.grid_k > 0:
                _k = (self.grid_k_list[idx - 1] if self.grid_k_list and idx - 1 < len(self.grid_k_list)
                      else self.grid_k)
                s_grids.append(torch.maximum(s_in, torch.full_like(s_in, s_t / _k)))
            else:
                s_grids.append(s_in * margin)
            s_in = outs[idx - 1]
        # Beacon's closed-form scale, injected instead of swept (row rve-beacon-scale-2026-11-20): a file of
        # per-hop, per-channel grids fitted by least squares to the fp16 activations of the same frames. The
        # weights are scaled by these grids below, so the injection has to happen HERE and not on `os` after
        # the build - `os` is what the epilogue divides by, `s_grids` is also what the weights were built on.
        _fit_path = _os.environ.get("RVE_INT8_GRID_FIT", "")
        if _fit_path and os.path.exists(_fit_path):
            import logging as _lgg
            import numpy as np
            _fit = np.load(_fit_path)
            _grids = [torch.from_numpy(_fit[f"grid_{i}"]).to(s_grids[0].device).float()
                      for i in range(len(s_grids))]
            if all(g.numel() == s_grids[i].numel() for i, g in enumerate(_grids)):
                s_grids = [g.reshape(s_grids[i].shape) for i, g in enumerate(_grids)]
                _lgg.getLogger("RVE").warning(
                    "int8 grid: FITTED per-hop scales from %s (Beacon closed form, %d hops) - the sweep is "
                    "bypassed", _fit_path, len(s_grids))
            else:
                _lgg.getLogger("RVE").warning(
                    "int8 grid: fit file %s does not match this model's %d hops - ignored", _fit_path,
                    len(s_grids))
        self._hop_grids = s_grids   # the per-hop grids this build baked into the weights
        _g0 = torch.full((self.cpad,), 1.0, device=s_grids[0].device, dtype=s_grids[0].dtype)
        _g0[: s_grids[0].numel()] = s_grids[0].reshape(-1)
        self._s_t1 = _g0.contiguous(); _fold_head_grid(self, s_act)  # opt-in: codes carry 1/s
        import logging as _lgg
        _lgg.getLogger("RVE").warning(
            "int8 grid: %s (RVE_INT8_GRID_K=%s, auto=%s) - s[c] = max(s_in[c], s_t/K)",
            "per-tensor" if self.per_tensor else (f"clamp K={self.grid_k:g}" if self.grid_k > 0
                                                  else "per-channel"),
            os.environ.get("RVE_INT8_GRID_K", "default"), self.grid_auto)

        identity = torch.full((self.cpad,), 1 << SHIFT, device=s_act.device, dtype=torch.int32)
        launches, s_in = [], s_act
        for idx, conv in enumerate(self.inner, start=1):
            s_out = outs[idx - 1]
            s_t = float(s_in.max()) * margin
            s_grid = s_grids[idx - 1]
            # per-channel grids: the input scale is inside the weights, so the epilogue's requant is the
            # identity - and that is not cosmetic, a non-identity m here would apply max(s_in) twice.
            m_int = (torch.round(s_in / s_t * (1 << SHIFT)).to(torch.int32)
                     if self.per_tensor else identity.clone()).contiguous()
            weight = conv.weight.detach().float()
            if not self.per_tensor:
                weight = weight * s_grid.view(1, -1, 1, 1)
            weight = _fold_smooth_weight(self, weight); w_sc = weight.abs().amax(dim=(1, 2, 3)) / 127.0
            w_q = torch.round(weight / w_sc.view(-1, 1, 1, 1)).clamp(-127, 127).to(torch.int8)
            tap = torch.zeros((9, self.cpad, self.cpad), device=w_q.device, dtype=torch.int8)
            tap[:, : self.feat, : self.feat] = torch.stack(
                [w_q[:, :, i, j].t() for i in range(3) for j in range(3)]).contiguous()

            def _pc(t, fill):
                """A per-output-channel vector padded to cpad with a neutral value."""
                out = torch.full((self.cpad,), fill, device=t.device, dtype=t.dtype)
                out[: t.numel()] = t.reshape(-1)
                return out.contiguous()

            # the scale the epilogue divides by: the next layer's grid in the folding modes, s_out in
            # per-tensor (where `m` does the conversion)
            os_next = s_grids[idx] if (not self.per_tensor and idx < len(self.inner)) else s_out; os_next = _fold_smooth_os(self, os_next)
            launches.append(dict(
                w=tap.contiguous(), m=_pc(m_int, 1 << SHIFT),
                vec=_pc(w_sc if not self.per_tensor else w_sc * s_t, 1.0),
                bias=_pc(conv.bias.detach().float(), 0.0),
                slope=_pc(self.inner_prelus[idx - 1].weight.detach().float(), 1.0),
                os=_pc(os_next, 1.0)))
            s_in = s_out
        # each hop's epilogue requants into the NEXT hop's per-tensor grid, so hop k gets hop k+1's
        # multiplier and the last hop gets the identity (it stays on its per-channel grid, as before)
        for k in range(len(launches)):
            launches[k]["mn"] = launches[k + 1]["m"] if k + 1 < len(launches) else identity
        if _os.environ.get("RVE_INT8_BIAS_CORR") == "1":
            shifts = self._bias_correction()
            for k, sh in enumerate(shifts):
                launches[k]["bias"] = (launches[k]["bias"] - sh).contiguous()
        self._launches = launches
        self._graph = None                      # a new calibration means new kernels/buffers: recapture
        self._graph_warmed = False
        self._graph_build_stamp = getattr(self, "_graph_build_stamp", 0) + 1
        if self.head_fused:
            self._build_head_fused()
        if self.tail_int8:
            self._build_tail_int8()
        return launches

    def _build_head_fused(self):
        """The head's (K, C) weight matrix for the fused kernel: lane k = c*9 + t, exactly as it indexes."""
        w = self._head_conv_plain.weight.detach().half()[:, :3]     # the widened head's zeros are dropped
        k = 32
        w32 = torch.zeros((k, self.cpad), device=w.device, dtype=torch.float16)
        for c in range(3):
            for i in range(3):
                for j in range(3):
                    # the row is cpad wide, the head has the model's own width: write the real channels only
                    w32[c * 9 + i * 3 + j, : w.shape[0]] = w[:, c, i, j]
        self._head_w32 = w32.contiguous()
        def _hc(t, fill):
            out = torch.full((self.cpad,), fill, device=t.device, dtype=t.dtype)
            out[: t.numel()] = t.reshape(-1)
            return out.contiguous()
        self._head_bias = _hc(self._head_conv_plain.bias.detach().float(), 0.0)
        self._head_slope = _hc(self.head_prelu.weight.detach().float(), 1.0)
        return w32

    def _build_tail_int8(self):
        """Fold the last hop's per-channel dequant scale into the tail's weights, quantise, pad to 16.

        `w'[k,o] = s_k * w[k,o]` is what makes the codes themselves the convolution's input; quantising `w'`
        per OUTPUT channel then gives the kernel's epilogue a single scale. The 12 -> 16 padding is zeros,
        which contributes nothing to any output and is therefore arithmetic-preserving.
        """
        cout = self.tail_conv.out_channels
        # `os` is cpad long; the tail's weight has the model's own input width, so take the real channels
        s_k = self._launches[-1]["os"].detach().float()[: self.tail_conv.in_channels]
        w_fold = self.tail_conv.weight.detach().float() * s_k.view(1, -1, 1, 1)
        sigma = (w_fold.abs().amax(dim=(1, 2, 3)) / 127.0).clamp_min(1e-12)
        w_q = torch.round(w_fold / sigma.view(-1, 1, 1, 1)).clamp(-127, 127).to(torch.int8)
        pad = 16
        taps = torch.zeros((9, self.cpad, pad), device=w_q.device, dtype=torch.int8)
        for i in range(3):
            for j in range(3):
                # w_q is (cout, cin, 3, 3), so its dim 1 is the tail's INPUT width - the channels to write;
                # the rest of the row is padding and stays zero
                taps[i * 3 + j, : w_q.shape[1], :cout] = w_q[:, :, i, j].t()
        self._tail_taps = taps.contiguous()
        self._tail_sigma = torch.zeros(pad, device=w_q.device, dtype=torch.float32)
        self._tail_sigma[:cout] = sigma
        self._tail_bias = torch.zeros(pad, device=w_q.device, dtype=torch.float32)
        self._tail_bias[:cout] = self.tail_conv.bias.detach().float()
        return taps

    def _halo_buffers(self, x, h, w):
        """Three (h+2, w+2, C) code buffers with a zeroed one-pixel border, reused across frames."""
        key = (x.shape[0], h, w)
        if getattr(self, "_halo_key", None) != key:
            self._halo = [torch.zeros((h + 2, w + 2, self.cpad), device=x.device, dtype=torch.int8)
                          for _ in range(3)]
            self._halo_key = key
        for p in self._halo:
            p[0, :, :] = 0
            p[-1, :, :] = 0
            p[:, 0, :] = 0
            p[:, -1, :] = 0
        return self._halo, key

    def _int8_buffers(self, x, h, w):
        """One allocation per shape for all three int8 buffers.

        Allocating the 133 MB quantise target inside the frame cost ~18 ms: a 133 MB cudaMalloc synchronises
        the device, and the phase clock charges the wait to whichever kernel comes next. Measured 20.3 ms for
        that phase in the app against 1.9 ms for the same kernel on the same tensor in isolation.
        """
        key = (x.shape[0], h, w)
        if getattr(self, "_buf_key", None) != key:
            # OPT-IN: these three buffers are the only 133 MB the hop writes and the nine taps read, and their codes are
            # 1.5-3.4 bits/byte of entropy (int8-hop-activation-entropy.txt). Allocating THEM (and nothing else) from a
            # pool backed by CU_MEM_ALLOCATION_COMP_GENERIC lets the memory system compress them with no kernel change.
            # Measured on the hop's pattern: 1.042x on real codes (the taps are L1/L2-local, so the DRAM win shows only
            # partly). RVE_COMPRESSIBLE_BUFFERS=1 turns it on; RVE_COMPRESSIBLE_ALLOC names the .so.
            pool = _compressible_pool() if str(os.environ.get("RVE_COMPRESSIBLE_BUFFERS", "0")) == "1" else None
            if pool is not None:
                with torch.cuda.use_mem_pool(pool):
                    self._buf = torch.empty((x.shape[0], h, w, self.cpad), device=x.device, dtype=torch.int8)
                    self._scratch_a = torch.empty_like(self._buf)
                    self._scratch_b = torch.empty_like(self._buf)
            else:
                self._buf = torch.empty((x.shape[0], h, w, self.cpad), device=x.device, dtype=torch.int8)
                self._scratch_a = torch.empty_like(self._buf)
                self._scratch_b = torch.empty_like(self._buf)
            self._buf_key = key
        return self._buf, self._scratch_a, self._scratch_b

    def graph_call(self, x):
        """The body through ONE CUDA graph: the codes are identical and 0.60 ms of host dispatch becomes 0.005.

        Measured 2026-12-08 (int8-hop-graph.txt): the shipped body under capture reproduces eager **bit for bit, 0
        codes differ of 12,441,600**, with the device time unchanged to 0.026 ms - a dispatch win, not a kernel change.
        Two things make it safe:

        * the graph binds to POINTERS, so the input is copied into a static buffer first (`copy_`);
        * **the output is COPIED out of the graph's buffer on every call.** Returning the graph's own tensor looks
          cheaper and is wrong: the render pipeline holds a frame's payload across several iterations, and with one
          buffer the picture froze - a real ffv1 pair showed **4 distinct frames of 96** (the capture frame plus a
          constant one), which is the pack ring's own 12.6 dB precedent in a new place. The 12.44 MB device-to-device
          copy costs ~8 us and keeps the identity.

        IT IS NOT WIRED INTO THE RENDER, for two measured reasons (int8-hop-graph.txt, GC01-GC10):

        * **end to end it moves nothing** - two interleaved rounds of 495 frames measured loop 33.69 (eager) against
          33.68 ms, because the enqueue overlaps device work and `final-sync` grows by the 1.4 ms the host span loses;
        * **inside the render it is only correct with the upload prefetch OFF** - a 96-frame ffv1 pair is 96/96 identical
          with `RVE_UPLOAD_OVERLAP=0` and **4 distinct frames of 96** with the prefetch on, where the body's INPUT keeps
          advancing (host probe: in2048 changes every frame) while its OUTPUT is frozen from the fifth call. That is a
          picture bug, not a rounding difference, and it is unexplained: the prefetch hand-off is ordered by an event the
          render thread waits on for its own stream, and this method's copy/replay run on the body stream.

        So this is LAB CODE: `hop_graph_probe.py` and `hop_graph_frames.py` drive it, and the render does not. Falls back
        to `__call__` on any capture failure, once and silently, because a graph is an optimisation and never a reason to
        fail a render.
        """
        if getattr(self, "_graph_broken", False):
            return self(x)
        if not x.is_contiguous():
            x = x.contiguous()
        if self._grids is None:
            self.calibrate(x)
        if self._launches is None:
            self._build()
        key = (tuple(x.shape), str(x.dtype), getattr(self, "_graph_build_stamp", 0))
        if getattr(self, "_graph", None) is None and not getattr(self, "_graph_warmed", False):
            # The FIRST call must be eager: Triton loads its module, resolves its launcher and warms the kernels there,
            # and any of that inside a capture aborts the capture (and can leave the context in an error state).
            self._graph_warmed = True
            return self(x)
        if getattr(self, "_graph", None) is None or getattr(self, "_graph_key", None) != key:
            try:
                torch.cuda.synchronize()          # no foreign work in flight while the capture runs
                self._graph_in = torch.empty_like(x).contiguous()
                self._graph_in.copy_(x)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                # CUDA EVENT QUERIES ARE ILLEGAL INSIDE A CAPTURE, and `debug_enabled()` is exactly the mode a
                # measurement run uses: `Event.elapsed_time()` blocks on the host and is refused while a stream is
                # capturing, which surfaces as the useless "operation failed due to a previous error during capture"
                # and leaves the context in an error state (so the eager fallback dies too). Measured 2026-12-08: the
                # clean probe - no RVE_LOG_DEBUG - captured the same body with 0 differing codes, and every render
                # with RVE_LOG_DEBUG=1 failed here.
                self._in_capture = True
                try:
                    with torch.cuda.graph(graph):
                        self._graph_out = self(x)
                finally:
                    self._in_capture = False
                # A CAPTURE RECORDS, IT DOES NOT COMPUTE: the kernels are not executed while the stream is
                # capturing, so `_graph_out` still holds the capture pool's uninitialised `torch.empty` - measured
                # 2026-12-08, the frame taken straight out of the capture differed in **12,441,600 of 12,441,600**
                # codes from eager, while every replay after it was bit-exact. The lab probe never saw this because
                # it replayed once before comparing. One replay here is the whole fix.
                graph.replay()
                self._graph = graph
                self._graph_key = key
                import logging as _lgg
                _lgg.getLogger("RVE").warning("int8 body: one CUDA graph captured (dispatch 0.60 -> 0.005 ms)")
            except Exception as exc:
                self._graph_broken = True
                self._graph = None
                self._graph_out = None
                import logging as _lgg
                _lgg.getLogger("RVE").warning("int8 body: CUDA graph capture failed (%s); staying eager", exc)
                return self(x)
            out = torch.empty_like(self._graph_out)
            out.copy_(self._graph_out)
            return out
        self._graph_in.copy_(x, non_blocking=True)
        self._graph.replay()
        out = torch.empty_like(self._graph_out)
        out.copy_(self._graph_out)          # the buffer is rewritten by the next replay; the frame outlives it
        return out

    def __call__(self, x):
        # THE BODY NEEDS A CONTIGUOUS NCHW FRAME. The head kernel indexes it as `c*H*W + y*W + x`, so a
        # non-contiguous view reads as garbage codes - and a view is exactly what
        # `torch.from_numpy(img).permute(2, 0, 1)` produces, which is how `Int8Probe` builds its calibration
        # frames. Measured 2026-11-20: on those frames the body read 100% of pixels >8 levels off its own fp16
        # model, while the render frame (contiguous, from `frame_to_tensor`) read 0.00001% - and the calibration
        # never noticed because it measures through the torch model, which handles strides.
        if not x.is_contiguous():
            if not getattr(self, "_layout_log", False):
                self._layout_log = True
                import logging as _lgl
                _lgl.getLogger("RVE").warning(
                    "int8 body: input was NOT contiguous (stride %s) - copying to contiguous NCHW, which the "
                    "head kernel requires; a view here reads as garbage codes", tuple(x.stride()))
            x = x.contiguous()
        import os as _os_dbg
        if _os_dbg.environ.get("RVE_DEBUG_INPUT") == "1" and not getattr(self, "_dbg_input", False):
            self._dbg_input = True
            import logging as _lgd
            _t = x.float()
            _lgd.getLogger("RVE").warning(
                "int8 INPUT  shape=%s dtype=%s  mean=%.5f min=%.5f max=%.5f  ch-mean=%s",
                tuple(x.shape), x.dtype, float(_t.mean()), float(_t.min()), float(_t.max()),
                [round(float(v), 5) for v in _t[0].mean(dim=(1, 2)).tolist()])
        if self._grids is None:
            self.calibrate(x)
        if self._launches is None:
            self._build()
        s_act, outs = self._grids
        h, w = x.shape[-2], x.shape[-1]
        n_pix = h * w
        grid = ((n_pix + self.block_m - 1) // self.block_m,)
        qgrid = ((n_pix + QB - 1) // QB,)

        # GPU time of the body, measured without synchronising inside the frame: the previous pair is
        # complete by now, so reading it costs nothing and charges no foreign work to us.
        import logging as _lg
        _prev = getattr(self, "_ev_pair", None)
        if _prev is not None and debug_enabled() and not getattr(self, "_in_capture", False):
            _s, _e, _n = _prev
            self._last_body_ms = _s.elapsed_time(_e)
            self._gpu_ms = getattr(self, "_gpu_ms", []) + [self._last_body_ms]
            if len(self._gpu_ms) % 8 == 0:
                _v = self._gpu_ms[-8:]
                _lg.getLogger("RVE").warning("int8 body GPU: %.2f ms/frame (last 8), frame %d",
                                             sum(_v) / len(_v), len(self._gpu_ms))
        import os as _os
        _quiet = (_os.environ.get("RVE_INT8_NO_EVENTS") == "1"
                  or getattr(self, "_in_capture", False))
        if not _quiet and not getattr(self, "_sync_dbg", False):
            self._sync_dbg = True
            try:
                torch.cuda.set_sync_debug_mode("warn")   # names any implicit synchronisation by stack
            except Exception:  # noqa: BLE001
                pass
        _mk = (lambda: torch.cuda.Event(True)) if not _quiet else (lambda: _NoEvent())
        _prevp = getattr(self, "_phase_ev", None)
        if _prevp is not None and debug_enabled() and not getattr(self, "_in_capture", False):
            _names = ("head", "quantise", "hops", "tail")
            _vals = [_a.elapsed_time(_b) for _a, _b in _prevp]
            self._phase_log = getattr(self, "_phase_log", 0) + 1
            if self._phase_log % 8 == 0:
                _lg.getLogger("RVE").warning(
                    "int8 phases: head %.1f  quantise %.1f  hops %.1f  tail %.1f  SUM %.1f  "
                    "BODY-TOTAL %.1f ms (gap %.1f)",
                    _vals[0], _vals[1], _vals[2], _vals[3], sum(_vals),
                    getattr(self, "_last_body_ms", -1.0),
                    getattr(self, "_last_body_ms", 0.0) - sum(_vals))
        _prevt = getattr(self, "_tail_ev", None)
        if _prevt is not None and debug_enabled() and not getattr(self, "_in_capture", False):
            _tv = [_a.elapsed_time(_b) for _a, _b in _prevt]
            self._tail_log = getattr(self, "_tail_log", 0) + 1
            if self._tail_log % 8 == 0:
                _lg.getLogger("RVE").warning(
                    "int8 tail: dequant %.2f  conv %.2f  shuffle %.2f  residual %.2f  SUM %.2f ms",
                    _tv[0], _tv[1], _tv[2], _tv[3], sum(_tv))
        _e0, _e1, _e2, _e3, _e4 = (_mk() for _ in range(5))
        _t1, _t2, _t3 = (_mk() for _ in range(3))
        _e0.record(); _start = _e0; _end = _e4
        with torch.no_grad():
            if self.head_fused:
                # One kernel from the frame to the codes: conv, bias, PReLU and the requant, so the
                # separate quantise pass - and the 265 MB fp16 activation it exists to compress -
                # disappear. The HEAD line reads ~0 and the QUANTISE line carries the kernel.
                buf = self._int8_buffers(x, h, w)[0]
                head_int8_kernel[grid](x.clamp(0.0, 1.0), self._head_w32, self._head_bias,
                                       self._head_slope, self._s_t1, buf, h, w, BLOCK_M=self.block_m,
                                       C=self.cpad, K=32, CIN=3, num_warps=self.warps)
                if not getattr(self, "_hf_log", False):
                    self._hf_log = True
                    _lg.getLogger("RVE").warning(
                        "int8 head FUSED: one kernel writes the codes (K=32 from a %d-channel head, "
                        "no separate quantise pass)", self._head_conv_plain.in_channels)
                _e1.record()
                _e2.record()
                _, self._scratch_a, self._scratch_b = self._int8_buffers(x, h, w)
            else:
                head = self.head_conv(x.clamp(0.0, 1.0))  # PReLU is fused into the quantise below
                _e1.record()
                # The fused Triton conversion is CORRECT once fed a contiguous tensor (the PReLU output is
                # not, and the kernel indexes raw memory as ch * n_pix + pix - that mismatch was the 98.34%
                # of differing codes), but making it contiguous costs more than the four torch passes it
                # replaces: 89.25 ms against 72.49 ms for this path, both certified at 0.00000%. So the
                # faster of the two correct versions is the torch one, and the measured win of the earlier
                # fusion was entirely the wrong codes, not the fusion.
                if not getattr(self, "_blog", False):
                    self._blog = True
                    _lg.getLogger("RVE").warning(
                        "int8 quantise branch: channels_last=%s contiguous=%s strides=%s shape=%s QB=%s",
                        head.is_contiguous(memory_format=torch.channels_last), head.is_contiguous(),
                        head.stride(), tuple(head.shape), QB)
                if head.is_contiguous(memory_format=torch.channels_last):
                    # the bytes are already NHWC: read them where they are, no transpose, no copy
                    buf = self._int8_buffers(x, h, w)[0]
                    quantise_nhwc_prelu[qgrid](head, self._s_t1, self._slope_half, buf, n_pix,
                                               BLOCK=QB, C=self.feat, num_warps=4)
                else:
                    # the head is plain contiguous NCHW here (the app's conv output). PReLU is FUSED into the
                    # conversion: F.prelu on this tensor allocates 265 MB per frame and the phase measured
                    # 20.2 ms against 1.6 ms for the kernel alone on the very same input.
                    buf = self._int8_buffers(x, h, w)[0]
                    # F.prelu allocates ~265 MB a frame and the phase measured 20.2 ms against 1.6 ms for the
                    # conversion alone. Both attempts to avoid that allocation (a fused Triton kernel, and
                    # torch.where with a reused `out=`) changed the picture to 2.15278% - identical in both,
                    # so the difference is in how PReLU is applied, not in the conversion, and it is not yet
                    # explained. Correctness first: this path certifies at 0.00823%, so it stays until the
                    # allocation cost is removed without moving the picture.
                    # F.prelu is ONE fused ATen kernel (read 265 + write 265 = 530 MB, 1.84 ms). The
                    # torch.where replacement I put here was three eager passes (1856 MB, ~6.4 ms) and made
                    # the phase 9.91 ms against 4.01 - it removed allocations that were already free
                    # (num_alloc_retries = 0) and paid for them with two extra sweeps. Measured A/B:
                    #   F.prelu + quantise      4.01 ms   codes identical to the reference
                    #   torch.where + quantise  9.91 ms   codes identical, 2.5x slower
                    #   fused Triton            1.71 ms   codes WRONG on 34.7% (max 205) - still broken
                    # FUSED head conversion: PReLU + quantisation in one pass (read 265 + write 133 = 398 MB)
                    # against F.prelu (530 MB) plus the conversion (398 MB). Five controlled tests - three
                    # sizes, all-positive slopes, mixed signs, and the model's own slope vector - agree with
                    # the two-pass version on 99.97% of codes (max 1). certify() is the authoritative check.
                    quantise_nchw_to_nhwc_prelu[qgrid](head, self._s_t1, self._slope_half, buf, n_pix,
                                                       BLOCK=QB, C=self.feat, num_warps=4)
                # a FRESH destination per hop, exactly as the validated recipe does. Reusing a ping-pong pair
                # measured 1.27525% at 512x512 where this measured 0.00000% on the same frame, the same grids
                # and the same launch parameters - the aliasing was the whole difference.
                # pre-allocated scratch: sixteen 132 MB allocations per frame measured ~22 ms of GPU time in
                # the app (70.8 ms there against 48.6 in the harness) where the allocator had to grow against a
                # fragmented pool. The destination cycles between two buffers and never returns to `buf`.
                key = (x.shape[0], h, w)
                _, self._scratch_a, self._scratch_b = self._int8_buffers(x, h, w)
                _e2.record()
            src, nxt = buf, self._scratch_a
            import time as _time
            _host_launch = 0.0
            _host_total0 = _time.perf_counter()
            if self.hop_halo:
                # zero-haloed buffers: hop 0 reads the plain quantised codes and writes a padded interior,
                # hops 1..14 pad-to-pad, the LAST hop writes the plain buffer the tail reads - so no pass
                # exists anywhere for the halo, only one border zeroing per frame
                consts, _ = self._halo_buffers(x, h, w)
                if not getattr(self, "_halo_log", False):
                    self._halo_log = True
                    _lg.getLogger("RVE").warning(
                        "int8 hops: ZERO-HALO buffers in use - %d launches unmasked, one border zeroing/frame",
                        len(self._launches))
                for k, launch in enumerate(self._launches):
                    if k == 0:
                        src_h, dst_h, rp, wp = buf, consts[0], 0, 1
                    elif k == len(self._launches) - 1:
                        src_h, dst_h, rp, wp = src, buf, 1, 0
                    else:
                        src_h, dst_h, rp, wp = src, consts[k % 3], 1, 1
                    _h0 = _time.perf_counter()
                    hop_padded_kernel[grid](src_h, launch["w"], launch["mn"], SHIFT, launch["vec"],
                                            launch["bias"], launch["slope"], launch["os"], dst_h, h, w,
                                            BLOCK_M=self.block_m, C=self.cpad, READ_PADDED=rp,
                                            WRITE_PADDED=wp, FOLD=self.fold, num_warps=self.warps)
                    _host_launch += _time.perf_counter() - _h0
                    src = dst_h
            else:
                for launch in self._launches:
                    dst = nxt
                    _h0 = _time.perf_counter()
                    body_prologue_kernel[grid](src, launch["w"], launch["mn"], SHIFT, launch["vec"],
                                               launch["bias"], launch["slope"], launch["os"], dst, h, w,
                                               BLOCK_M=self.block_m, C=self.cpad, num_warps=self.warps,
                                               FOLD=self.fold)
                    _host_launch += _time.perf_counter() - _h0
                    src = dst
                    nxt = self._scratch_b if dst is self._scratch_a else self._scratch_a
            if not self.head_fused and not getattr(self, "_probe_done", False):
                self._probe_done = True
                # the same kernel, alone, in the app's own process: is it slow or is it waiting?
                # (not run when the head is fused: there is no separate quantise pass to time)
                _cs, _ce = torch.cuda.Event(True), torch.cuda.Event(True)
                for _ in range(3):
                    quantise_nchw_to_nhwc[qgrid](head, s_act.contiguous(), buf, n_pix,
                                                 BLOCK=QB, C=self.feat, num_warps=4)
                torch.cuda.synchronize()
                _cs.record()
                for _ in range(5):
                    quantise_nchw_to_nhwc[qgrid](head, s_act.contiguous(), buf, n_pix,
                                                 BLOCK=QB, C=self.feat, num_warps=4)
                _ce.record(); torch.cuda.synchronize()
                _lg.getLogger("RVE").warning(
                    "int8 quantise ALONE: %.2f ms/call  (allocated %.0f MB, reserved %.0f MB, peak %.0f MB)",
                    _cs.elapsed_time(_ce) / 5.0,
                    torch.cuda.memory_allocated() / 2**20, torch.cuda.memory_reserved() / 2**20,
                    torch.cuda.max_memory_allocated() / 2**20)
            _host_loop = (_time.perf_counter() - _host_total0) * 1000.0
            self._host_log = getattr(self, "_host_log", 0) + 1
            if self._host_log % 8 == 0:
                _lg.getLogger("RVE").warning(
                    "int8 host: 16 launches cost %.2f ms of HOST (%.3f ms each); whole hop loop %.2f ms",
                    _host_launch * 1000.0, _host_launch * 1000.0 / 16.0, _host_loop)
            _e3.record()
            # The input's memory format is worth 2.5x for this 64 -> 12 layer: 5.296 ms contiguous NCHW
            # against 2.098 through a channels_last view, measured in isolation
            # (harness/scripts/tail_conv_probe.py), and C_out 12 -> 16 changes nothing, so it is the VIEW and not
            # tensor-core tile fill. Converting the WEIGHTS instead also speeds the conv up but moved the
            # shuffle and residual from 0.40 + 0.93 to 0.82 + 2.13 ms, so it is not the lever it looks like.
            # RVE_TAIL_NHWC=0 restores the old contiguous path for an A/B.
            channels_last = str(os.environ.get("RVE_TAIL_NHWC", "1")).lower() not in ("0", "false", "no")
            if self.tail_shuffle:
                # conv + shuffle + residual, one launch. Same two additions on the same 12 values in the same
                # order, so this is a fold and not an approximation - byte-identity is the acceptance.
                _t1.record()
                if not getattr(self, "_ts_log", False):
                    self._ts_log = True
                    _lg.getLogger("RVE").warning(
                        "int8 tail FUSED with shuffle+residual: one kernel, scale %d", self.tail_scale)
                if self.out_yuv10:
                    # conv + shuffle + residual + 10-bit limited-range colour, one kernel, straight into the
                    # pipe's planar yuv420p10le layout: 12 bytes per input pixel (6 uint16 samples) instead of
                    # the fp16 RGB intermediate plus tensor_to_yuv420p10.
                    if not getattr(self, "_ty10_log", False):
                        self._ty10_log = True
                        _lg.getLogger("RVE").warning(
                            "int8 tail writes the payload: yuv420p10le %.2f MB directly from the epilogue "
                            "(no fp16 RGB intermediate, pack copies instead of converting), matrix %s",
                            12.0 * n_pix / 2**20, self.yuv10_matrix)
                    kr, kg, kb = yuv10_luma_coefficients(self.yuv10_matrix)
                    out = torch.empty(6 * n_pix, device=x.device, dtype=torch.uint16)
                    tail_int8_yuv10_kernel[grid](src, self._tail_taps, self._tail_sigma, self._tail_bias,
                                                 x.clamp(0.0, 1.0), out, h, w, BLOCK_M=self.block_m,
                                                 CIN=self.cpad, COUT=self.tail_conv.out_channels,
                                                 COUT_PAD=16, SCALE=self.tail_scale,
                                                 KR=kr, KG=kg, KB=kb, num_warps=self.warps)
                elif self.out_yuv:
                    # conv + shuffle + residual + matrix-aware limited-range colour, one kernel, straight
                    # into the pipe's yuv420p layout: 6 bytes per input pixel, no second pass and no cat().
                    # 4 Y in the 2H x 2W plane, then U and V in two H x W planes. LEGACY_BT709 keeps the
                    # shipped bt709 chroma literals so the default path stays byte-identical; every other
                    # matrix uses the coefficients derived from KR/KG/KB.
                    from ...utils.YuvMatrices import luma_coefficients, normalize_matrix
                    yuv8_key = normalize_matrix(self.yuv8_matrix) or "bt709"
                    kr, kg, kb = luma_coefficients(yuv8_key)
                    legacy_bt709 = 1 if yuv8_key == "bt709" else 0
                    if not getattr(self, "_ty_log", False):
                        self._ty_log = True
                        _lg.getLogger("RVE").warning(
                            "int8 tail writes the payload: yuv420p %.2f MB directly from the epilogue "
                            "(no fp16 RGB intermediate, pack copies instead of converting), matrix %s",
                            6.0 * n_pix / 2**20, yuv8_key)
                    out = torch.empty(6 * n_pix, device=x.device, dtype=torch.uint8)
                    tail_int8_yuv_kernel[grid](src, self._tail_taps, self._tail_sigma, self._tail_bias,
                                               x.clamp(0.0, 1.0), out, h, w, BLOCK_M=self.block_m,
                                               CIN=self.cpad, COUT=self.tail_conv.out_channels,
                                               COUT_PAD=16, SCALE=self.tail_scale,
                                               KR=kr, KG=kg, KB=kb, LEGACY_BT709=legacy_bt709,
                                               num_warps=self.warps)
                else:
                    final = torch.empty((x.shape[0], h * self.tail_scale, w * self.tail_scale, 3),
                                        device=x.device, dtype=torch.float16)
                    tail_int8_shuffle_kernel[grid](src, self._tail_taps, self._tail_sigma,
                                                   self._tail_bias, x.clamp(0.0, 1.0), final, h, w,
                                                   BLOCK_M=self.block_m, CIN=self.cpad,
                                                   COUT=self.tail_conv.out_channels, COUT_PAD=16,
                                                   SCALE=self.tail_scale, num_warps=self.warps)
                    out = final.permute(0, 3, 1, 2)      # a channels_last view, no copy
                _t2.record()
                _t3.record()
                _end.record()
                self._tail_ev = ((_e3, _t1), (_t1, _t2), (_t2, _t3), (_t3, _e4))
                self._ev_pair = (_start, _end, 0)
                self._phase_ev = ((_e0, _e1), (_e1, _e2), (_e2, _e3), (_e3, _e4))
                return out
            if self.tail_int8:
                # One kernel instead of two: the dequant scale is already inside the weights, so the
                # last hop's codes are the tail convolution's input and the pass between them is gone.
                # The fused kernel lands on the CONV line; the dequant line reads ~0 by construction.
                _t1.record()
                tail_out = torch.empty((x.shape[0], h, w, self.tail_conv.out_channels),
                                       device=x.device, dtype=torch.float16)
                tail_int8_kernel[grid](src, self._tail_taps, self._tail_sigma, self._tail_bias, tail_out,
                                       h, w, BLOCK_M=self.block_m, CIN=self.cpad,
                                       COUT=self.tail_conv.out_channels, COUT_PAD=16,
                                       num_warps=self.warps)
                _conv = tail_out.permute(0, 3, 1, 2)      # a channels_last view, no copy
                _t2.record()
            else:
                if channels_last:
                    last_nhwc = torch.empty((x.shape[0], h, w, self.cpad), device=x.device,
                                            dtype=torch.float16)
                    dequantise_nhwc[qgrid](src, self._launches[-1]["os"].contiguous(), last_nhwc, n_pix,
                                           BLOCK=QB, C=self.feat, num_warps=4)
                    last = last_nhwc.permute(0, 3, 1, 2)  # a channels_last view, no copy
                else:
                    last = torch.empty((x.shape[0], self.feat, h, w), device=x.device, dtype=torch.float16)
                    dequantise_nhwc_to_nchw[qgrid](src, self._launches[-1]["os"].contiguous(), last, n_pix,
                                                   BLOCK=QB, C=self.feat, num_warps=4)
                _t1.record()
                _conv = self.tail_conv(last)
                _t2.record()
            out = self.model.upsampler(_conv)
            _t3.record()
            out = out + torch.nn.functional.interpolate(x.clamp(0.0, 1.0), scale_factor=self.scale,
                                                        mode="nearest")
            _end.record()
            self._tail_ev = ((_e3, _t1), (_t1, _t2), (_t2, _t3), (_t3, _e4))
        self._ev_pair = (_start, _end, 0)
        self._phase_ev = ((_e0, _e1), (_e1, _e2), (_e2, _e3), (_e3, _e4))
        return out

    # ---- picking the grid clamp at start-up ------------------------------------------------------------
    @staticmethod
    def skip_sweep(score_default: float, skip_below: float = 0.01) -> bool:
        """Is the default already clean enough that the sweep cannot change the decision?

        The ladder's largest gain is 7.1x, so a default reading `skip_below` lands at `7.1 x skip_below` in the
        best case - 0.01% x 7.1 = 0.071%, still inside the 0.1% bar but only just, which is the point: above this
        the sweep can buy real margin AT the bar, below it the switch only improves a number that is already
        orders inside. The threshold is argued from the maximum gain, not from a 3-frame-to-494-frame multiplier,
        because no such multiplier exists between the two references (the smoke test compares against the model,
        the pair against the engine); the 0.002 -> 0.01 move on 2026-11-20 also accounts for the 3x gap between
        the pick's six-frame score and the ladder's three-frame one (realesr: 0.0165% against 0.0504%).
        """
        return score_default <= skip_below

    @staticmethod
    def choose_grid_k(scores: dict, default: float = 2.0, guard: float = 2.0) -> float:
        """Which K to keep, given each candidate's gross-error share on HELD-OUT frames.

        One guard, and it is the whole point: the winner must be at least `guard` times better than the default,
        or the default stays. On three frames the difference between two adjacent K values is often a single
        pixel, so an unguarded pick would chase noise - Epsilon (1.4x at K=3 over K=2) and LUDVAE (1.0x) are
        exactly those cases, and both are left alone by this rule.
        """
        if not scores:
            return default
        best = min(scores, key=scores.get)
        if default in scores:
            if scores[best] >= scores[default]:
                return default                      # a tie or worse: the default wins, and ties are common
            if scores[best] * guard > scores[default]:
                return default                      # not a clear enough win to be worth the change
        return best

    def pick_grid_k(self, holdout, candidates=(2.0, 3.0), guard: float = 2.0,
                    default: float = 2.0, skip_below: float = 0.01):
        """Build at each candidate K, score the app's own gate on `holdout`, keep the winner under the guard.

        `holdout` must be frames the certificate will NOT use: choosing on the frames you certify on makes the
        gate pass by construction.

        Two decisions from the ladder, both measured rather than assumed:

        * the candidate set is {K=2, K=3}, not {1,2,3,4}. K=1 was never the winner on any of the 22 models, and
          K=3 captures the outcome wherever K=4 does except film clip, where dropping K=4 costs 0.0029 -> 0.0157 -
          still six times inside the bar. Two candidates on six frames costs the same as four on three, and a
          label built on six frames is closer to the 494-frame statistic than one built on three.
        * `skip_below`: when K=2's own share is already this small, the sweep cannot matter. Raised from 0.002% to
          0.002% to 0.01% on 2026-11-20 by reading the whole ladder rather than one row: 14 of 22 models are at or
          below 0.002%, 5 sit between 0.003% and 0.017% and gain 3-4x from another K on a quantity that is still
          6-30x inside the bar, and 3 are near the bar (LUDVAE 0.04478%, realesr 0.05038%, Epsilon 0.09616%).
          0.01 is set from the POPULATION DIFFERENCE, not from the ladder alone: the pick scores six frames the
          certificate does not use, and on realesr that score reads 0.0165% against the ladder's 0.0504% - a 3x
          gap between two honest populations. A threshold at the ladder's own number would therefore skip the
          model the sweep exists for; 0.01 keeps it in (0.0165 > 0.01) and still skips Custom (0.0006%).
        """
        import time as _t

        was_yuv = self.out_yuv
        was_yuv10 = self.out_yuv10
        self.out_yuv = False
        self.out_yuv10 = False
        t_build = t_score = 0.0
        try:
            with torch.no_grad():
                refs = [self.model(f.clamp(0.0, 1.0)).float() for f in holdout]

            _built = {"k": None}

            def score(k: float) -> float:
                """Build at K and read the app's own gate on the holdout frames."""
                nonlocal t_build, t_score
                self.grid_k, self.per_tensor = float(k), False
                self._launches = None
                _b = _t.perf_counter()
                self._build()
                _built["k"] = float(k)
                t_build += _t.perf_counter() - _b
                worst = 0.0
                _s = _t.perf_counter()
                for f, ref in zip(holdout, refs):
                    with torch.no_grad():
                        got = self(f).float()
                    d = ((got - ref).abs() * 255.0).amax(dim=1)
                    worst = max(worst, float((d > 8).float().mean()) * 100.0)
                t_score += _t.perf_counter() - _s
                return worst

            # FAIL FAST: the default is scored first and checked against certify() before any other candidate is
            # built. When they disagree the pick refuses, and spending the other three builds first bought nothing.
            # The check is also the only thing standing between a broken reference and a silent wrong choice.
            scores = {float(default): score(default)}
            self._pick_probe = None
            if self.skip_sweep(scores[float(default)], skip_below):
                # already comfortably clean: the sweep cannot change the decision
                self._pick_timing = (round(t_build, 2), round(t_score, 2))
                self._pick_skipped = True
                self.grid_k, self.per_tensor = float(default), False
                # NO REBUILD: `score(default)` above already built this body at K=default. Measured 2026-11-20:
                # the redundant build was 1.2 s of a 2.4 s sweep, paid on every model whose K=2 is clean.
                return float(default), scores
            self._pick_skipped = False
            _sh, _ok = self.certify(holdout[0])
            if scores[float(default)] > 10.0 * max(_sh, 1e-6) and scores[float(default)] > 1.0:
                raise RuntimeError(
                    f"pick refused after one build: its own score for K={default:g} is "
                    f"{scores[float(default)]:.4f}% but certify reads {_sh:.5f}% on the same frame - the "
                    f"references here are not the body's output")
            for k in candidates:
                if float(k) == float(default):
                    continue
                scores[float(k)] = score(k)
            self._pick_timing = (round(t_build, 2), round(t_score, 2))
            best = self.choose_grid_k(scores, default=default, guard=guard)
            self.grid_k, self.per_tensor = best, False
            if _built["k"] != float(best):
                self._launches = None
                self._build()
            return best, scores
        finally:
            self.out_yuv = was_yuv
            self.out_yuv10 = was_yuv10

    # ---- self-certification: the body has to prove itself on the frame it calibrated on
    def certify(self, x, bar: float = FIRST_FRAME_SANITY):
        """Share of pixels this body puts more than 8 levels away from the fp16 model, on `x`.

        This is a GROSS-ERROR gate on ONE frame, not a picture acceptance. What it exists for: at
        1920x1080 a body whose grid does not cover the activations reads **3.53%** against the validated
        pipeline's 0.00004%, and 0.00000% at 256x256 with 1.23% at 512x512 - an error that grows with
        resolution, which is the signature of a coverage bug. A body that cannot clear a gross gate on its
        own calibration frame must not serve a frame, however fast it is.

        What it cannot do, and used to pretend to: certify the picture. The project's acceptance statistic
        is `bar_share` = 0.1% of pixels on the WORST frame of a spread sample (n>=2); one frame has no
        population, and on this material the number it produces is dominated by which frame the clip opens
        on (0.00000% on BD sample's frame 1 against a whole-clip 0.53% body-vs-engine). Borrowing the
        acceptance bar here also risked the failure class this project has already paid for once - a
        correct body silently refusing on a hard first frame. The picture is judged on renders.
        """
        with torch.no_grad():
            ref = self.model(x.clamp(0.0, 1.0)).float()
            # the payload path returns bytes, not an RGB tensor: the gross gate needs the tensor, so
            # turn the packing off for the one call that compares against the model
            _yuv, self.out_yuv = self.out_yuv, False
            _yuv10, self.out_yuv10 = self.out_yuv10, False
            try:
                got = self(x).float()
            finally:
                self.out_yuv = _yuv
                self.out_yuv10 = _yuv10
        diff = ((got - ref).abs() * 255.0).amax(dim=1)
        share = float((diff > 8).float().mean()) * 100.0
        return share, self.sanity_ok(share, bar)

    @staticmethod
    def sanity_ok(share: float, bar: float = FIRST_FRAME_SANITY) -> bool:
        """Would a body reading `share` on its first frame be allowed to serve?

        Pure, so the separation can be pinned without a GPU. The numbers are the record's: valid bodies
        read 0.00000-0.01917% against the model (and 0.28825% with a deliberately broken grid margin
        x1.5), a coverage bug reads 3.53% at 1080p, and two broken correction experiments read 29.5% and
        100%. The gate sits at 1.0% - ~3.5x above the worst valid reading and ~3.5x below the smallest
        observed bug.
        """
        return share <= bar

    # ---- a helper the render can ask for a one-line verdict, as TileProbe does
    @staticmethod
    def supports(model):
        """Can this body take the int8 path: n>=2 inner convs and a tail, at 64 channels, head wrapped or not.

        The count is not sixteen - it is whatever the model has (the hop loop is data-driven). The width is the
        kernel's `C` constexpr: any multiple of 16 compiles, and 64 is the one the tile tuning was measured at.
        """
        try:
            convs = [m for m in model.body if isinstance(m, torch.nn.Conv2d)]
            head = list(model.body)[0]
            rest = convs[1:] if isinstance(head, torch.nn.Conv2d) else convs
            width = int(rest[0].out_channels)
            return len(rest) >= 3 and width >= 8      # padded to the next power of two inside the body
        except Exception:  # noqa: BLE001
            return False


# ---- opt-in SmoothQuant-style outlier migration ------------------------------------------------------
# These helpers sit AFTER the class on purpose: REPORT.md and the WSP reading guide cite executable lines
# of this module by NUMBER, so an insertion above line 851 makes those locators stale. The three call sites
# in __init__/_build are one-line appends to existing statements; all the new logic hangs off them here.
#
# y = (X diag(s)^-1) (diag(s) W) is an IDENTITY before quantisation. Dividing the codes by s and folding s
# into the layer's weights BEFORE the existing quantiser re-derives w_sc means the integer dot computes the
# original convolution, so neither the bias, the PReLU nor the epilogue needs a second scale table. The same
# vector is reused at every hop: it comes from the calibration maxima of the FIRST hop's input and that
# first hop's weights, so it depends on the clip and the model but never on a render frame.


def smooth_scales(act_max, weight_max, alpha: float = 0.5, floor: float = 1e-8):
    """s[c] = max|X[c]|^alpha / max|W[c]|^(1-alpha), one value per INPUT channel.

    Both inputs are RAW maxima (not the /127 grids). Everything is fp32: the model runs in half, where a
    power of a large activation overflows; the floor keeps dead activations and zero weights finite.
    """
    a = act_max.detach().float().reshape(-1).clamp_min(floor)
    w = weight_max.detach().float().reshape(-1).clamp_min(floor)
    return (torch.pow(a, alpha) / torch.pow(w, 1.0 - alpha)).clamp_min(floor)


def is_smooth_noop(s) -> bool:
    """True when every channel's scale is exactly one, i.e. the transform is the identity."""
    return bool(torch.all(s.detach().float() == 1.0).item())


def _pad_smooth(s, width: int):
    """A per-channel vector padded to the kernel width with neutral (one) values."""
    out = torch.ones(width, device=s.device, dtype=s.dtype)
    out[: s.numel()] = s.reshape(-1)
    return out.contiguous()


def _init_smooth(body):
    """Read the opt-ins. With the default \"0\" no scale is computed and no path changes."""
    body.smooth = str(os.environ.get("RVE_INT8_SMOOTH", "0")).lower() in ("1", "true", "yes")
    try:
        body.smooth_alpha = float(os.environ.get("RVE_INT8_SMOOTH_ALPHA", "0.5"))
    except ValueError:
        body.smooth_alpha = 0.5
    body._smooth_s = None



_COMP_POOL = None


def _compressible_pool():
    """A torch MemPool backed by the compressible VMM allocator, created once (RVE_COMPRESSIBLE_ALLOC names the .so)."""
    global _COMP_POOL
    if _COMP_POOL is None:
        so = os.environ.get("RVE_COMPRESSIBLE_ALLOC", "")
        if not so:
            return None
        alloc = torch.cuda.memory.CUDAPluggableAllocator(so, "my_malloc", "my_free")
        _COMP_POOL = torch.cuda.MemPool(alloc)
        import logging as _lgp
        _lgp.getLogger("RVE").warning("int8 body: buffers allocated from a COMPRESSIBLE pool (%s)", so)
    return _COMP_POOL


def _fold_head_grid(body, s_act):
    """Compute s from the calibration grids, then carry 1/s in every grid that produces codes.

    `_s_t1` is the head quantise's divisor; each launch's `os` is the divisor in the hop's epilogue. Scaling
    both by s makes the codes describe the smoothed input. The layers' weights get the matching s below.
    """
    body._smooth_s = None
    if not body.smooth:
        return
    wmax = body.inner[0].weight.detach().float().abs().amax(dim=(0, 2, 3))
    s = smooth_scales(s_act * 127.0, wmax, body.smooth_alpha)
    if is_smooth_noop(s):
        return
    body._smooth_s = s
    # the bias-correction simulation quantises UNFOLDED weights, so it must divide by the raw grid
    body._smooth_base_t1 = body._s_t1.clone()
    body._s_t1 = (body._s_t1 * _pad_smooth(s, body.cpad)).contiguous()
    import logging as _lgs
    _lgs.getLogger("RVE").warning(
        "int8 smooth: alpha=%.3g, s range [%.4g, %.4g], layers folded %d",
        body.smooth_alpha, float(s.min()), float(s.max()), len(body.inner))


def _fold_smooth_weight(body, weight):
    """diag(s) into this hop's INPUT channels, before the existing per-output-channel quantiser."""
    if body._smooth_s is None:
        return weight
    return weight * body._smooth_s.view(1, -1, 1, 1)


def _fold_smooth_os(body, os_next):
    """diag(s)^-1 into the codes this hop writes for the following layer (and the tail's dequant)."""
    if body._smooth_s is None:
        return os_next
    return os_next * body._smooth_s
