import os
import math

import gc
from .torch_utils import TorchUtils
from .upscale_model_wrapper import UpscaleModelWrapper
import torch as torch
import torch.nn.functional as F
import sys
import time
from time import sleep

from ..utils.util import log, CudaChecker
from ..utils.frame import Frame

# Diagnostic: with RVE_TRT_SPLIT=1 the model stream is synced before the output Frame is
# built, so `last_model_ms` is attributable to the engine instead of overlapping with
# the Frame's construction. It costs that overlap, so it is never a production path.
_SPLIT_TIMING = os.environ.get("RVE_TRT_SPLIT") == "1"


def pipe_is_yuv8(high_bitdepth: bool, pipe_pixel_format: str) -> bool:
    """Does the packer emit 8-bit planar yuv420p on this pipe?

    The WRITER's answer is `FFmpegBuffers._pipe_input_pixel_format()`, and it reads the same string, so
    this must be derived from the pipe format and nothing else. It used to be derived from the bit depth
    alone (`RVE_YUV8 != 0 and not high_bitdepth`), which diverges on exactly one combination: an 8-bit
    source whose declared matrix the packer cannot honour. `RenderVideo` keeps rgb24 for that case while
    a bit-depth-only packer still packed yuv - 1.5 bytes per pixel on a pipe the writer read as 3, i.e.
    a torn frame with nothing failing loudly (found 2026-11-20, row
    rve-yuv8-flag-divergence-2026-11-20; the same class as the P010/planar mismatch, ledger C4).
    Since the 8-bit packer is matrix-aware, supported declarations (bt709/bt601/bt2020) use the
    `yuv420p` pipe; `RVE_YUV8=0` or an unsupported matrix leaves the pipe non-yuv420p and this reads
    "not yuv8".
    """
    forced = str(os.environ.get("RVE_PIPE", "") or "").strip().lower()
    if forced:
        return (not high_bitdepth) and forced == "yuv420p"
    return (not high_bitdepth) and str(pipe_pixel_format or "").strip().lower() == "yuv420p"


def pipe_is_yuv10(high_bitdepth: bool, pipe_pixel_format: str) -> bool:
    """Does the 10-bit pipe carry packed planar yuv420p10le (not rgb48le and not p010le)?

    `RVE_PIPE=rgb48le` restores the RGB pipe for an A/B, and `RVE_P010` selects the interleaved P010 layout;
    the tail kernel writes planar yuv420p10le only, so both opt-outs must keep the RGB tail. This mirrors
    `UpscalePytorch._pack_yuv` and the `yuv10_output` flag the Frame receives.
    """
    return (bool(high_bitdepth) and str(pipe_pixel_format or "").lower() == "yuv420p10le"
            and str(os.environ.get("RVE_PIPE", "")).lower() != "rgb48le")

HAS_PYTORCH_CUDA = CudaChecker().HAS_PYTORCH_CUDA
import numpy as np
def process_output(output, hdr_mode):
    # Step 1: Squeeze the first dimension
    output = np.squeeze(output, axis=0)

    # Step 2: Permute axes from (C, H, W) to (H, W, C)
    output = np.transpose(output, (1, 2, 0))

    # Step 3: Clamp values to the range [0, 1]
    output = np.clip(output, 0, 1)

    # Step 4: Multiply by scaling factor
    scale_factor = 65535.0 if hdr_mode else 255.0
    output = output * scale_factor

    # Step 5: Convert to appropriate dtype
    dtype = np.uint16 if hdr_mode else np.uint8
    output = output.astype(dtype)

    return output

class UpscalePytorch:
    """A class for upscaling images using PyTorch.

    Args:
        modelPath (str): The path to the model file.
        device (str, optional): The device to use for inference. Defaults to "default".
        tile_pad (int, optional): The padding size for tiles. Defaults to 10.
        precision (str, optional): The precision mode for the model. Defaults to "auto".
        width (int, optional): The width of the input image. Defaults to 1920.
        height (int, optional): The height of the input image. Defaults to 1080.
        backend (str, optional): The backend for inference. Defaults to "pytorch".
        trt_workspace_size (int, optional): The workspace size for TensorRT. Defaults to 0.
        trt_cache_dir (str, optional): The cache directory for TensorRT. Defaults to modelsDirectory().

    Attributes:
        tile_pad (int): The padding size for tiles.
        dtype (torch.dtype): The data type for the model.
        device (torch.device): The device used for inference.
        model (torch.nn.Module): The loaded model.
        width (int): The width of the input image.
        height (int): The height of the input image.
        scale (float): The scale factor of the model.

    Methods:
        handlePrecision(precision): Handles the precision mode for the model.
        loadModel(modelPath, dtype, device): Loads the model from file.
        bytesToFrame(frame): Converts bytes to a torch tensor.
        tensorToNPArray(image): Converts a torch tensor to a NumPy array.
        renderImage(image): Renders an image using the model.
        renderToNPArray(image): Renders an image and returns it as a NumPy array.
        renderImagesInDirectory(dir): Renders all images in a directory.
        getScale(): Returns the scale factor of the model.
        saveImage(image, fullOutputPathLocation): Saves an image to a file.
        renderTiledImage(image, tile_size): Renders a tiled image."""

    @torch.inference_mode()
    def __init__(
        self,
        modelPath: str,
        device="default",
        tile_pad: int = 10,
        precision: str = "auto",
        width: int = 1920,
        height: int = 1080,
        tilesize: int = 0,
        backend: str = "pytorch",
        gpu_id: int = 0,
        hdr_mode: bool = False,
        high_bitdepth: bool | None = None,
        override_upscale_scale: int | None = None,
        # trt options
        trt_workspace_size: int = 0,
        trt_optimization_level: int | str = "auto",
        trt_tiling_level: str = "full",
        trt_timing_iters: int = 8,
        trt_streams: int = 1,
        pipe_pixel_format: str = "yuv420p10le",
        tile_reuse: bool = False,
        tile_lr: int = 512,
        tile_halo: int = 18,
        tile_threshold: float = 0.35,
        tile_max_chain: int = 2,
        trt_max_aux_streams: int | None = None,
        trt_debug: bool = False,
        trt_static_shape: bool = False,
        preflight: str = "auto",
        preflight_frames: int | None = None,
        trt_flavor: str | None = None,
        profile_path: str | None = None,
        allow_fastpath_shell: bool | None = None,
        int8_fit: str | None = None,

    ):
        self.torchUtils = TorchUtils(width=width, height=height,hdr_mode=hdr_mode,device_type=device,
                                     high_bitdepth=high_bitdepth)  
        device = self.torchUtils.handle_device(device, gpu_id=gpu_id)
        self.dtype = self.torchUtils.handle_precision(precision)
        self._fastpath_requested = allow_fastpath_shell
        if int8_fit is not None:
            self.int8Fit = int8_fit
        # the tile path's halo; the experiment that decides whether 18 is enough needs to vary
        # it without a rebuild flag, so an env override is honoured (RVE_TILE_HALO)
        self.tile_pad = int(os.environ.get("RVE_TILE_HALO", tile_pad) or tile_pad)
        self.device = device
        self.videoWidth = width
        self.videoHeight = height
        self.tilesize = tilesize
        self.tile = [self.tilesize, self.tilesize]
        self.modelPath = modelPath
        self.backend = backend
      
        self.trt_workspace_size = trt_workspace_size
        self.trt_optimization_level = trt_optimization_level
        self.trt_tiling_level = trt_tiling_level
        self.trt_timing_iters = trt_timing_iters
        self.preflight = preflight
        self.preflight_frames = preflight_frames
        self.trt_flavor = trt_flavor
        self.profile_path = profile_path
        self._trt_profile_meta = None
        # >1 loads that many independent engine contexts and pipelines frames through them:
        # one execution context cannot be used from two CUDA streams, so the win has to come
        # from separate contexts (the approach vs-mlrt reports as 1.7-2.0x on Ada).
        # MEASURED DEAD END (2026-11-15): with 2 contexts on this app's torchscript engines the
        # render time does not change (4.25 -> 4.27 s for 94 frames) and the output diverges
        # from the single-stream one (Y-PSNR 25 dB, not a frame shift), i.e. two torch.jit.load
        # modules of the same engine do not give independent execution contexts. Kept behind
        # the flag for reference; anything >1 falls back to 1 with a warning.
        self.num_streams = max(1, int(trt_streams))
        if self.num_streams > 1:
            from ..utils.util import log as _log
            _log("trt_streams > 1 is not supported (shared execution context corrupts output); using 1")
            self.num_streams = 1
        self._slot_models = []
        self._slot_streams = []
        self._slot_busy = []
        self._slot_i = 0
        self._pending = []          # [(tensor, event, pts)] results not yet emitted, with the source's own time
        self._slot_models_ready = False
        self.tile_reuse = tile_reuse
        self.tile_threshold = tile_threshold
        self.tile_max_chain = tile_max_chain
        self.tile_upscaler = None
        self._prev_hr = None
        if tile_reuse:
            # the model is fully convolutional: run it on tile windows instead of whole frames
            self.tilesize = tile_lr
            self.tile = [tile_lr, tile_lr]
            self.tile_pad = int(os.environ.get("RVE_TILE_HALO", tile_halo) or tile_halo)
        self.trt_aux_streams = trt_max_aux_streams
        self.trt_debug = trt_debug
        
        self.hdr_mode = hdr_mode         
        self.high_bitdepth = hdr_mode if high_bitdepth is None else high_bitdepth
        #: Luma matrix the 10-bit pipe packer must use; set by the renderer from the SOURCE's colour space (this
        #: app's "HDR mode" is also the 10-bit deep-colour switch, so the flag cannot decide the matrix: a 10-bit
        #: bt709 clip packed with bt2020 coefficients measured mean |d| 3.72 against the rgb48 reference where bt709
        #: measured 1.92).
        self.yuv10_matrix = None
        #: Luma matrix for the 8-bit packer, set by the renderer from the source's colour space
        #: (`bt709` default, `bt601`, `bt2020`); output frames and the int8 tail carry it.
        self.yuv8_matrix = None
        # 8-bit planar YUV pipe, ON by default since 2026-11-18 (RVE_YUV8=0 reverts to rgb24).
        # Half the host traffic of rgb24 and no ffmpeg scale filter; the A/B that cleared it is in
        # harness/docs/PERFORMANCE.md (two titles: mean |delta| 0.12-0.17 levels, worst frame 1 px over the
        # 8-level bar on one title, none on the other).
        # The decision follows the PIPE FORMAT, not the bit depth: the writer is told the same string and
        # these two must never disagree (see pipe_is_yuv8).
        self.pipe_pixel_format = pipe_pixel_format
        self.yuv8_output = pipe_is_yuv8(self.high_bitdepth, pipe_pixel_format)
        self.gpu_id = gpu_id
        # stage profiling (read by RenderVideo's summary)
        self.last_inference_ms = 0.0
        self.last_convert_ms = 0.0

        self.trt_static_shape = trt_static_shape

        # streams
        self.stream = self.torchUtils.init_stream(gpu_id=gpu_id)
        self.f2tstream = self.torchUtils.init_stream(gpu_id=gpu_id)
        self.prepareStream = self.torchUtils.init_stream(gpu_id=gpu_id)
        self.convertStream = self.torchUtils.init_stream(gpu_id=gpu_id)
        self._load()

    def _fastpath_allowed(self) -> bool:
        """Whether this job can never need weights and may use the metadata-backed shell."""
        if self.backend != "tensorrt":
            return False
        if os.environ.get("RVE_RAW_TRT", "0") == "1":
            return False
        if str(os.environ.get("RVE_TRT_FASTPATH", "1")).lower() in ("0", "false", "no"):
            return False
        forced = str(getattr(self, "int8Fit", "fp16") or "fp16").lower()
        if forced in ("int8", "auto"):
            return False
        if self._fastpath_requested is False:
            return False
        return True

    def _drop_fastpath_shell(self, reason: str, dtype) -> None:
        """Re-acquire the full model wrapper before a build or rebuild needs weights."""
        self.upscale_model_wrapper = UpscaleModelWrapper(
            model_path=self.modelPath,
            device=self.device,
            precision=dtype,
        )
        self.dtype = self.upscale_model_wrapper.get_precision()
        self.scale = self.upscale_model_wrapper.get_scale()
        log(f"trt cache fastpath: {reason}; loaded full model")

    @torch.inference_mode()
    def _load(self):

        self.trt_min_shape = [128, 128]
        self.trt_opt_shape = [1920, 1080]
        self.trt_max_shape = [1920, 1920]
        

        if self.videoWidth > 1920 or self.videoHeight > 1920 and not self.trt_static_shape:
            log("The video resolution is very large for TensorRT dynamic shape and will use a lot of VRAM, falling back to static shape")
            self.trt_static_shape = True

        if self.videoWidth < 128 or self.videoHeight < 128 and not self.trt_static_shape:
            log("The video resolution is too small for TensorRT dynamic shape, falling back to static shape")
            self.trt_static_shape = True

        
        cache_dir = os.path.dirname(self.modelPath)
        _requested_dtype = self.dtype
        _shell_allowed = self._fastpath_allowed()

        _t_model_wrapper = time.perf_counter()
        with self.torchUtils.run_stream(self.prepareStream):
            shell_metadata = None
            if _shell_allowed:
                from . import trt_engine_cache as _cache_module
                _select_metadata = getattr(_cache_module, "select_fastpath_metadata", None)
                if _select_metadata is not None:
                    try:
                        _selected = _select_metadata(cache_dir, self.modelPath, log=log)
                        if isinstance(_selected, tuple) and len(_selected) == 2 \
                                and isinstance(_selected[0], dict):
                            shell_metadata, _reason = _selected
                    except Exception as error:  # noqa: BLE001 - a bad metadata lookup must fail closed
                        log(f"trt cache fastpath: metadata lookup failed: {error}; using full model load")
            if shell_metadata is not None:
                self.upscale_model_wrapper = UpscaleModelWrapper.from_fastpath_metadata(
                    shell_metadata,
                    device=self.device,
                    precision=(torch.float16 if shell_metadata["precision"] == "fp16"
                               else torch.float32),
                )
                log(f"trt cache fastpath: metadata-backed wrapper for "
                    f"{shell_metadata['model_fingerprint']['basename']} "
                    f"(arch={shell_metadata['arch_name']}, scale={shell_metadata['model_scale']}x, "
                    f"params={shell_metadata['param_count']})")
            else:
                self.upscale_model_wrapper = UpscaleModelWrapper(
                    model_path=self.modelPath,
                    device=self.device,
                    precision=_requested_dtype
                )
            # A model whose descriptor declares supports_half=False (e.g. NAFNet) falls back
            # to float32 inside the wrapper; the engine build and input identity must follow
            # the resolved precision, not the originally requested dtype.
            self.dtype = self.upscale_model_wrapper.get_precision()
            self.scale = self.upscale_model_wrapper.get_scale()
            log(f"phase: model wrapper {(time.perf_counter() - _t_model_wrapper) * 1000.0:.0f} ms")
            
            match self.scale:
                case 1:
                    modulo = 4
                case 2:
                    modulo = 2
                case _:
                    modulo = 1
            if self.tile_reuse:
                from .TiledUpscale import TiledUpscaler, divisor_tile
                # A square core that does not divide the frame pays for a full halo window on a
                # clipped tail: 1920x1080 at 512 px is 12 windows of 548x548, i.e. 1.74x the
                # frame's area for 1.0x of its pixels. Sizing the cores to divide each axis
                # (480x540 here) makes the grid exact: 8 windows, 1.15x.
                self.tile_h = divisor_tile(self.videoHeight, self.tilesize)
                self.tile_w = divisor_tile(self.videoWidth, self.tilesize)
                self.tile_upscaler = TiledUpscaler(
                    tile_lr=self.tile_h,
                    tile_w=self.tile_w,
                    halo_lr=self.tile_pad,
                    threshold=self.tile_threshold,
                    max_chain=self.tile_max_chain,
                    # RVE_TILE_STAT=max judges a tile by its worst block instead of its mean:
                    # a mean lets a moving object inside one tile average itself away, which is
                    # the same blindness the frame gate had (measured: peaks of 98 levels).
                    tile_stat=os.environ.get("RVE_TILE_STAT", "mean"),
                )
                engine_h, engine_w = self.tile_upscaler.tile_shape
                self.pad_w = math.ceil(engine_w / modulo) * modulo
                self.pad_h = math.ceil(engine_h / modulo) * modulo
                tiles = (math.ceil(self.videoHeight / self.tile_h)
                         * math.ceil(self.videoWidth / self.tile_w))
                log(f"Tile reuse enabled: {self.tile_w}x{self.tile_h} LR cores (WxH) + "
                    f"{self.tile_pad}px halo -> engine {self.pad_w}x{self.pad_h} (WxH), "
                    f"{tiles} tiles, "
                    f"{tiles * self.pad_w * self.pad_h / (self.videoWidth * self.videoHeight):.3f}x "
                    f"the frame's area")
            elif all(t > 0 for t in self.tile):
                self.pad_w = (
                    math.ceil(
                        min(self.tile[0] + 2 * self.tile_pad, self.videoWidth) / modulo
                    )
                    * modulo
                )
                self.pad_h = (
                    math.ceil(
                        min(self.tile[1] + 2 * self.tile_pad, self.videoHeight) / modulo
                    )
                    * modulo
                )
            else:
                modulo = 1 if self.videoWidth < 720 or self.videoHeight < 720 else 1
                self.pad_w = math.ceil(self.videoWidth / modulo) * modulo
                self.pad_h = math.ceil(self.videoHeight / modulo) * modulo

            if self.backend == "tensorrt":
                self.tensorrt_example_inputs = (self.upscale_model_wrapper.get_dummy_input(self.pad_w, self.pad_h),) # gotta make a tuple cause im dumb.
                arch_name = self.upscale_model_wrapper.get_arch_name()
                params = self.upscale_model_wrapper.get_param_count()
                precision_label = "fp16" if self.dtype == torch.float16 else "fp32"
                from .preflight import requires_strict_fp32
                strict_fp32 = requires_strict_fp32(arch_name)
                if self.trt_optimization_level == "auto":
                    from .trt_level_adapter import predict_build5_s, resolve_level
                    from .trt_runtime_select import (
                        current_selection_flavor,
                        median_measured_build_s,
                    )

                    measured_level_build = None
                    if getattr(self, "profile_path", None):
                        level_flavor = current_selection_flavor(getattr(self, "preflight", "auto"))
                        if level_flavor:
                            measured_level_build = median_measured_build_s(
                                self.profile_path,
                                flavor=level_flavor,
                                model_arch=arch_name,
                                params=params,
                                width=self.pad_w,
                                height=self.pad_h,
                                precision=precision_label,
                                opt_level=5,
                            )
                    resolved = resolve_level(
                        "auto", arch_name, params, self.pad_w, self.pad_h,
                        measured_build_s=measured_level_build,
                    )
                    predicted = predict_build5_s(arch_name, params, self.pad_w, self.pad_h)
                    log(f"TensorRT optimization level auto -> {resolved} for {arch_name} "
                        f"({self.pad_w}x{self.pad_h}, predicted level-5 build "
                        f"{'unknown' if predicted is None else f'{predicted:.0f}s'})")
                    self.trt_optimization_level = resolved
                from .preflight import (
                    candidate_flavors,
                    format_decision,
                    generation_for_capability,
                    resolve_preflight,
                )
                from . import trt_engine_cache as _cache_module
                from .trt_engine_cache import (
                    KIND_RAW,
                    KIND_TORCHSCRIPT,
                    EngineIdentity,
                    cached_engine_flavors,
                    prelu_rewrite_tag,
                    update_manifest,
                )
                _build_engine_metadata = getattr(_cache_module, "build_engine_metadata", None)
                _record_built_engine = getattr(_cache_module, "record_built_engine", None)
                from .trt_flavor import (
                    FLAVOR_AUTO,
                    FLAVORS,
                    available_flavors,
                    normalize_flavor,
                )
                from ..version import __version__

                static_dimensions = f"{self.pad_w}x{self.pad_h}"

                for i in range(2):
                    self.trt_min_shape[i] = math.ceil(self.trt_min_shape[i] / modulo) * modulo
                    self.trt_opt_shape[i] = math.ceil(self.trt_opt_shape[i] / modulo) * modulo
                    self.trt_max_shape[i] = math.ceil(self.trt_max_shape[i] / modulo) * modulo

                dynamic_dimensions = (
                    f"min-{self.trt_min_shape[0]}x{self.trt_min_shape[1]}"
                    f"_opt-{self.trt_opt_shape[0]}x{self.trt_opt_shape[1]}"
                    f"_max-{self.trt_max_shape[0]}x{self.trt_max_shape[1]}"
                )
                gpu_name = torch.cuda.get_device_name(self.device)
                try:
                    capability = torch.cuda.get_device_capability(self.device)
                except Exception:
                    capability = None
                generation = generation_for_capability(capability)
                head_pad = 0
                if getattr(self, "upscale_model_wrapper", None) is not None:
                    head_pad = int(self.upscale_model_wrapper.get_head_pad() or 0)
                pin_env = normalize_flavor(os.environ.get("RVE_TRT_FLAVOR", FLAVOR_AUTO))
                raw_env = os.environ.get("RVE_RAW_TRT", "0") == "1"
                static_kind = KIND_RAW if raw_env else KIND_TORCHSCRIPT
                dynamic_kind = KIND_TORCHSCRIPT

                def _identities_for(flavor: str, tensorrt_version: str, torch_tensorrt_version: str):
                    common_identity = dict(
                        flavor=flavor,
                        tensorrt_version=tensorrt_version,
                        torch_tensorrt_version=torch_tensorrt_version,
                        model=os.path.basename(self.modelPath),
                        precision="fp16" if self.dtype == torch.float16 else "fp32",
                        gpu=gpu_name,
                        opt_level=self.trt_optimization_level,
                        # strict-fp32 graphs (NAFNet) must never reuse an engine built with
                        # TF32 enabled, nor hand a TF32-disabled engine to a non-strict path
                        disable_tf32=strict_fp32,
                        # tiling is not part of the plan's own metadata, so it has to be
                        # in the file name or a stale non-tiled engine would be reused
                        tiling=self.trt_tiling_level,
                        # the head padding is a graph change, not engine metadata: without it in the
                        # name a cached unpadded engine would be served for a padded model (and the
                        # other way round). Ledger E19.
                        headpad=head_pad,
                        # the RTX PReLU rewrite is a graph change too: tag the engine so an old
                        # unfused plan is not served for the rewritten graph (issue #52).
                        prelu=prelu_rewrite_tag(flavor),
                        workspace=self.trt_workspace_size,
                        appendix=__version__,
                    )
                    static = EngineIdentity(
                        **common_identity, resolution=static_dimensions, kind=static_kind,
                    )
                    dynamic = EngineIdentity(
                        **common_identity, dynamic_bounds=dynamic_dimensions, kind=dynamic_kind,
                    )
                    return static, dynamic

                _t_trt_runtime_import = time.perf_counter()
                # With both stacks installed, --preflight auto must choose the vendor root
                # before torch_tensorrt/tensorrt is imported. At this point the model arch,
                # parameter count, padded shape, frame count and engine cache are known, so
                # the choice can use the cache and build/run estimate instead of defaulting
                # to standard at process start.
                from .trt_runtime_select import (
                    ensure_runtime_flavor,
                    profile_measured_overrides,
                )
                try:
                    resolved_opt_level = int(self.trt_optimization_level)
                except (TypeError, ValueError):
                    resolved_opt_level = 3
                ensure_runtime_flavor(
                    getattr(self, "preflight", "auto"),
                    arch_name=arch_name,
                    params=params,
                    width=self.pad_w,
                    height=self.pad_h,
                    frames=getattr(self, "preflight_frames", None),
                    cache_dir=os.path.dirname(self.modelPath),
                    identity_factory=lambda flavor, trt_version, tt_version: _identities_for(
                        flavor, trt_version, tt_version
                    )[0 if self.trt_static_shape else 1],
                    profile_path=getattr(self, "profile_path", None),
                    precision=precision_label,
                    opt_level=resolved_opt_level,
                    generation=generation,
                    strict_fp32=strict_fp32,
                )
                from . import tensor_rt_handler as _trt_handler_module
                from .tensor_rt_handler import TorchTensorRTHandler, load_or_rebuild
                log(f"phase: trt runtime import {(time.perf_counter() - _t_trt_runtime_import) * 1000.0:.0f} ms")

                _t_trt_preflight = time.perf_counter()
                # Cache lookup happens BEFORE the preflight build estimate: a compatible cached
                # engine has zero build wait, so the expensive anchor estimate is skipped.
                runtime_flavor = _trt_handler_module._flavor_from_package_name(
                    _trt_handler_module._runtime_package_name()
                )
                selectable = candidate_flavors(
                    runtime_flavor=runtime_flavor,
                    installed_flavors=available_flavors(),
                    pinned_flavor=pin_env if pin_env in FLAVORS else None,
                )
                tensorrt_version = _trt_handler_module.trt.__version__
                torch_tensorrt_version = _trt_handler_module.torch_tensorrt.__version__

                identities_by_flavor = {}
                for flavor in selectable:
                    static_identity, dynamic_identity = _identities_for(
                        flavor, tensorrt_version, torch_tensorrt_version,
                    )
                    identities_by_flavor[flavor] = (static_identity, dynamic_identity)
                chosen_identities = {
                    flavor: (pair[0] if self.trt_static_shape else pair[1])
                    for flavor, pair in identities_by_flavor.items()
                }
                cached_flavors = cached_engine_flavors(
                    os.path.dirname(self.modelPath), chosen_identities,
                )

                measured_build_s, measured_ms_per_frame = profile_measured_overrides(
                    getattr(self, "profile_path", None),
                    flavors=selectable,
                    arch_name=arch_name,
                    params=params,
                    width=self.pad_w,
                    height=self.pad_h,
                    precision=precision_label,
                    opt_level=resolved_opt_level,
                )
                self.preflight_decision = resolve_preflight(
                    getattr(self, "preflight", "auto"),
                    arch_name=arch_name,
                    params=params,
                    width=self.pad_w,
                    height=self.pad_h,
                    frames=getattr(self, "preflight_frames", None),
                    available_flavors=selectable,
                    cached_flavors=cached_flavors,
                    pinned_flavor=pin_env if pin_env in FLAVORS else None,
                    measured_build_s=measured_build_s or None,
                    measured_ms_per_frame=measured_ms_per_frame or None,
                    generation=generation,
                    strict_fp32=strict_fp32,
                )
                log(format_decision(self.preflight_decision))
                chosen_flavor = self.preflight_decision.flavor or selectable[0]
                trtHandler = TorchTensorRTHandler(
                    model_parent_path=os.path.dirname(self.modelPath),
                    trt_optimization_level=self.trt_optimization_level,
                    preflight=self.preflight_decision.resolved,
                    trt_flavor=chosen_flavor,
                    # RVE_TRT_DEBUG=1 makes torch_tensorrt print how it partitioned the graph - which
                    # ops stayed in torch and how many TRT sub-engines it built. That is the only way
                    # to see whether a graph change splits the engine (ledger E23).
                    debug=os.environ.get("RVE_TRT_DEBUG") == "1",
                    strict_fp32=strict_fp32,
                )
                self.trt_handler = trtHandler
                self.trt_flavor = trtHandler.flavor
                pair = identities_by_flavor.get(trtHandler.flavor)
                if pair is None:
                    # The handler's runtime resolved a different (already-imported) stack than the
                    # candidate list expected: recompute the names for the actual flavor.
                    pair = _identities_for(
                        trtHandler.flavor,
                        _trt_handler_module.trt.__version__,
                        _trt_handler_module.torch_tensorrt.__version__,
                    )
                static_identity, dynamic_identity = pair
                identities = {static_identity.base_name(): static_identity,
                              dynamic_identity.base_name(): dynamic_identity}
                self.trt_engine_static_name = static_identity.base_name()
                self.trt_engine_dynamic_name = dynamic_identity.base_name()
                self.trt_engine_name = self.trt_engine_static_name if self.trt_static_shape else self.trt_engine_dynamic_name
                engine_kind = static_kind if self.trt_static_shape else dynamic_kind
                self._engine_kind = engine_kind
                log(f"phase: trt preflight {(time.perf_counter() - _t_trt_preflight) * 1000.0:.0f} ms")

                _t_engine_load = time.perf_counter()
                chosen_identity = identities.get(self.trt_engine_name)
                if shell_metadata is not None and chosen_identity is not None:
                    _validate_fastpath = getattr(_cache_module, "validate_fastpath_engine", None)
                    if _validate_fastpath is not None:
                        _ok, _reason = _validate_fastpath(
                            cache_dir, shell_metadata, chosen_identity, self.modelPath, log=log,
                        )
                        if not _ok:
                            self._drop_fastpath_shell(_reason, _requested_dtype)
                            shell_metadata = None

                def _shell_active():
                    return bool(getattr(self.upscale_model_wrapper, "is_fastpath_shell", lambda: False)())

                def _record_built(engine_name):
                    identity = identities.get(engine_name)
                    if identity is None:
                        return
                    entry = None
                    if _build_engine_metadata is not None:
                        wrapper = self.upscale_model_wrapper
                        try:
                            entry = _build_engine_metadata(
                                self.modelPath,
                                model_scale=int(self.scale or wrapper.get_scale()),
                                arch_name=wrapper.get_arch_name() or "",
                                param_count=int(wrapper.get_param_count() or 0),
                                precision=("fp16" if self.dtype == torch.float16 else "fp32"),
                                headpad=int(wrapper.get_head_pad() or 0),
                                inference_mode=wrapper.get_inference_mode() or "spandrel",
                                input_channels=int(wrapper.get_input_channels()),
                            )
                        except Exception as error:  # noqa: BLE001 - metadata must never break a build
                            log(f"trt engine metadata not recorded for {engine_name}: {error}")
                    else:
                        update_manifest(cache_dir, identity)
                        return
                    _record_built_engine(cache_dir, identity, entry)

                def _build_and_save(engine_name, kind, shapes):
                    if _shell_active():
                        self._drop_fastpath_shell("engine build requires model weights", _requested_dtype)
                    trt_engine = trtHandler.build_engine(
                        self.upscale_model_wrapper.get_model(),
                        self.dtype,
                        self.device,
                        example_inputs=self.tensorrt_example_inputs,
                        trt_engine_name=engine_name,
                        trt_multi_precision_engine=False,
                        num_avg_timing_iters=self.trt_timing_iters,
                        tiling_optimization_level=self.trt_tiling_level,
                        dynamic_shapes=shapes,
                        kind=kind,
                    )
                    trtHandler.save_engine(
                        trt_engine,
                        engine_name,
                        example_inputs=self.tensorrt_example_inputs,
                        kind=kind,
                    )
                    _record_built(engine_name)
                    return trt_engine

                _fingerprint_ok = getattr(_cache_module, "engine_metadata_fingerprint_ok", None)
                def _stale_by_fingerprint(engine_name):
                    if _fingerprint_ok is None:
                        return False
                    filename = getattr(identities.get(engine_name), "filename", None)
                    if filename is None:
                        return False
                    return not _fingerprint_ok(cache_dir, filename(), self.modelPath, log=log)

                chosen_dynamic_shapes = None
                if not self.trt_static_shape:
                    self.trt_min_shape.reverse()
                    self.trt_opt_shape.reverse()
                    self.trt_max_shape.reverse()

                    _height = torch.export.Dim("height", min=self.trt_min_shape[0] // modulo, max=self.trt_max_shape[0] // modulo)
                    _width = torch.export.Dim("width", min=self.trt_min_shape[1] // modulo, max=self.trt_max_shape[1] // modulo)
                    dim_height = _height * modulo
                    dim_width = _width * modulo
                    chosen_dynamic_shapes = {"x": {2: dim_height, 3: dim_width}}
                rebuild_shapes = chosen_dynamic_shapes
                if (_stale_by_fingerprint(self.trt_engine_name)
                        or not trtHandler.check_engine_exists(self.trt_engine_name, kind=engine_kind)):
                    try:
                        _build_and_save(self.trt_engine_name, engine_kind, chosen_dynamic_shapes)
                    except Exception as e:
                        if chosen_dynamic_shapes is not None:
                            print(f"ERROR: building TensorRT engine with dynamic shapes, trying without.\n", file=sys.stderr)
                            self.trt_engine_name = self.trt_engine_static_name
                            self._engine_kind = static_kind
                            engine_kind = static_kind
                            if (_stale_by_fingerprint(self.trt_engine_static_name)
                                    or not trtHandler.check_engine_exists(self.trt_engine_static_name, kind=static_kind)):
                                try:
                                    _build_and_save(self.trt_engine_static_name, static_kind, None)
                                except Exception as static_error:
                                    raise RuntimeError(
                                        f"Failed to build TensorRT engine: {static_error}\n"
                                    ) from static_error
                        else:
                            raise RuntimeError(
                                f"Failed to build TensorRT engine: {e}\n"
                            )
                chosen_name = self.trt_engine_name
                chosen_kind = self._engine_kind
                if chosen_name == self.trt_engine_static_name:
                    rebuild_shapes = None

                def _rebuild_current():
                    if _shell_active():
                        self._drop_fastpath_shell("cached engine rebuild required", _requested_dtype)
                    _build_and_save(chosen_name, chosen_kind, rebuild_shapes)

                model = load_or_rebuild(
                    trtHandler, chosen_name, _rebuild_current, kind=chosen_kind,
                )
                self.upscale_model_wrapper.load_model(model)
                log(f"phase: engine load {(time.perf_counter() - _t_engine_load) * 1000.0:.0f} ms")
                if self.num_streams > 1:
                    engine_path = trtHandler.engine_path(
                        self.trt_engine_name, kind=self._engine_kind,
                    )
                    self._slot_models = [model]
                    for _ in range(self.num_streams - 1):
                        self._slot_models.append(TorchTensorRTHandler.load_engine_path(engine_path).eval())
                measured_build = None
                build_seconds = getattr(trtHandler, "build_seconds", None)
                if isinstance(build_seconds, dict):
                    measured_build = build_seconds.get(self.trt_engine_name)
                if measured_build is None and getattr(trtHandler, "last_build_engine", None) == self.trt_engine_name:
                    measured_build = getattr(trtHandler, "last_build_s", None)
                if (measured_build is None
                        and getattr(self, "_trt_profile_engine_name", None) == self.trt_engine_name):
                    # hotUnload/hotReload re-enters _load on the same instance: the engine was
                    # really built by THIS process in the first pass, the reload only loaded it.
                    measured_build = getattr(self, "_trt_profile_build_s", None)
                self._trt_profile_engine_name = self.trt_engine_name
                self._trt_profile_build_s = measured_build
                self._trt_profile_meta = {
                    "flavor": trtHandler.flavor,
                    "model_arch": arch_name or "",
                    "params": int(params or 0),
                    "width": int(self.pad_w),
                    "height": int(self.pad_h),
                    "precision": precision_label,
                    "opt_level": resolved_opt_level,
                    "build_s": measured_build,
                }
                

        self.torchUtils.clear_cache()
        self.torchUtils.sync_all_streams()

    def trt_profile_measurement(self):
        """Measured metadata for the local GPU profile (None outside the TRT path)."""
        meta = getattr(self, "_trt_profile_meta", None)
        return dict(meta) if isinstance(meta, dict) else None

    @torch.inference_mode()
    def hotUnload(self):
        self.upscale_model_wrapper = None
        gc.collect()
        self.torchUtils.clear_cache()
        if HAS_PYTORCH_CUDA:
            torch.cuda.reset_max_memory_allocated()
            torch.cuda.reset_max_memory_cached()

    @torch.inference_mode()
    def hotReload(self):
        self._load()
    
    @torch.inference_mode()
    def __call__(self, image: Frame) -> Frame:
        if self.num_streams > 1 and self.tile_upscaler is None and self.backend == "tensorrt":
            return self._call_pipelined(image)
        return self._call_single(image)

    @torch.inference_mode()
    def _call_pipelined(self, image: Frame) -> Frame:
        """Run frames through N independent engine contexts, emitting N-1 frames late.

        One execution context cannot serve two streams, so each slot owns its own engine.
        Frame t goes to slot t % N; the frame emitted is t - (N-1), i.e. latency grows by
        N-1 frames and the GPU keeps N inferences in flight. The last N-1 frames come out
        through flush(), which RenderVideo calls when the reader ends.
        """
        dtype = image.dtype
        image_pts = image.pts     # `del image` below: the source's own time must outlive it
        gpu_id = image.gpu_id
        device = image.device
        _t0 = time.perf_counter()
        with self.torchUtils.run_stream(self.f2tstream):  # type: ignore
            image_tensor = image.get_frame_tensor()
        del image
        self.torchUtils.sync_stream(self.f2tstream)
        self.last_convert_ms = (time.perf_counter() - _t0) * 1000.0

        if not self._slot_models_ready:
            self._slot_streams = [self.torchUtils.init_stream(gpu_id=gpu_id)
                                  for _ in range(self.num_streams)]
            self._slot_busy = [False] * self.num_streams
            self._slot_models_ready = True

        slot = self._slot_i
        self._slot_i = (self._slot_i + 1) % self.num_streams
        stream = self._slot_streams[slot]
        if self._slot_busy[slot]:
            # the previous frame on this slot must be done with its input buffer
            torch.cuda.current_stream().wait_stream(stream)
        with self.torchUtils.run_stream(stream):
            out = self._slot_models[slot](image_tensor)
        event = torch.cuda.Event()
        event.record(stream)
        self._slot_busy[slot] = True
        self._pending.append((out, event, image_pts))

        if len(self._pending) <= self.num_streams - 1:
            # first passes: nothing has completed a full lap yet -> keep latency honest by
            # returning nothing and letting RenderVideo skip the frame
            return None
        result, ev, result_pts = self._pending.pop(0)
        ev.synchronize()
        retFrame = Frame(self.backend, self.videoWidth * self.scale, self.videoHeight * self.scale,
                         device=device, gpu_id=gpu_id, hdr_mode=self.hdr_mode, dtype=dtype,
                         high_bitdepth=self.high_bitdepth)
        retFrame.pts = result_pts      # the source frame's own time, carried through the N-1 frame pipeline
        # 10-bit output ships the pipe as yuv420p10le, HDR included: the packer converts with the source's matrix
        # (`bt2020` under HDR) instead of handing ffmpeg rgb48le, which is 6 bytes/pixel for a frame the encoder stores
        # at 3 (measured 2026-11-23: 37.3 vs 18.7 MB/frame, writer 15.5 vs 6.9 ms/frame).
        retFrame.yuv10_output = bool(self.high_bitdepth) and self._pack_yuv()
        retFrame.yuv10_matrix = self._pipe_matrix()
        retFrame.yuv8_output = self.yuv8_output
        retFrame.yuv8_matrix = self._pipe_matrix8()
        retFrame.set_frame_tensor(result)
        return retFrame

    @staticmethod
    def _pack_yuv() -> bool:
        """Whether the pipe carries packed yuv420p10le (`RVE_PIPE=rgb48le` restores the old RGB pipe for an A/B)."""
        return str(os.environ.get("RVE_PIPE", "")).lower() != "rgb48le"

    def _pipe_matrix(self) -> str:
        """The luma coefficients for the 10-bit packer: the source's own, else bt709 (SDR) / bt2020 (HDR)."""
        return str(self.yuv10_matrix or ("bt2020" if self.hdr_mode else "bt709")).lower()

    def _pipe_matrix8(self) -> str:
        """The luma coefficients for the 8-bit packer: the source's canonical matrix, else bt709."""
        from ..utils.YuvMatrices import normalize_matrix
        return normalize_matrix(self.yuv8_matrix) or "bt709"

    @torch.inference_mode()
    def flush(self):
        """Emit frames still inside the pipeline. Returns a list of Frame objects."""
        frames = []
        while self._pending:
            result, ev, result_pts = self._pending.pop(0)
            ev.synchronize()
            f = Frame(self.backend, self.videoWidth * self.scale, self.videoHeight * self.scale,
                      device=self.device, gpu_id=getattr(self, "gpu_id", 0), hdr_mode=self.hdr_mode,
                      dtype=self.dtype, high_bitdepth=self.high_bitdepth)
            f.pts = result_pts
            f.yuv10_output = bool(self.high_bitdepth) and self._pack_yuv()
            f.yuv10_matrix = self._pipe_matrix()
            f.yuv8_output = self.yuv8_output
            f.yuv8_matrix = self._pipe_matrix8()
            f.set_frame_tensor(result)
            frames.append(f)
        return frames

    def _assert_model_geometry(self, output, *, expected=None, path: str = "") -> None:
        """Refuse an output tensor whose geometry is not the one the writer was told.

        `Frame(...)` is built at `videoWidth * scale` and everything downstream - the override resize,
        the pipe, the writer's `-s` - is told that size, so a model emitting another stride turns into
        a silent crop or a reshape failure in a thread with no window to report it. The load-time probe
        in `UpscaleModelWrapper` is what makes the scale true; this is the check that a tensor which
        contradicts it cannot reach a writer that trusts it (measured live 2026-11-23: a descriptor at
        4x, frames at 2x).
        """
        shape = getattr(output, "shape", None)
        if shape is None or len(shape) != 4:
            return  # the int8 tail hands back a packed uint8 payload, not an image tensor
        want_h, want_w = expected if expected is not None else (
            int(self.videoHeight) * int(self.scale), int(self.videoWidth) * int(self.scale))
        got_h, got_w = int(shape[-2]), int(shape[-1])
        if (got_h, got_w) != (int(want_h), int(want_w)):
            raise ValueError(
                f"model {os.path.basename(self.modelPath)} returned {got_w}x{got_h}, but this render "
                f"sizes its output for scale {self.scale} ({want_w}x{want_h}); the model's own stride "
                f"and the scale the writer will be told disagree ({path or 'render path'})")

    @torch.inference_mode()
    def _call_single(self, image: Frame) -> Frame:
        dtype = image.dtype
        image_pts = image.pts     # `del image` below (line ~566): the source's own time must outlive the frame object
        gpu_id = image.gpu_id
        device = image.device
        # host timeline of the whole inference window, no synchronisation of our own
        import logging as _lgt
        _h = {"t0": time.perf_counter()}
        with self.torchUtils.run_stream(self.f2tstream):  # type: ignore
            image_tensor = image.get_frame_tensor()
        import os as _os_dbg
        if _os_dbg.environ.get("RVE_DEBUG_INPUT") == "1" and not getattr(self, "_dbg_input", False):
            self._dbg_input = True
            import logging as _lgd
            _t = image_tensor.float()
            _lgd.getLogger("RVE").warning(
                "fp16 INPUT shape=%s dtype=%s  mean=%.5f min=%.5f max=%.5f  ch-mean=%s",
                tuple(image_tensor.shape), image_tensor.dtype, float(_t.mean()), float(_t.min()),
                float(_t.max()), [round(float(v), 5) for v in _t[0].mean(dim=(1, 2)).tolist()])
        _h["upload"] = time.perf_counter()
        del image
        self.torchUtils.sync_stream(self.f2tstream)
        _h["upload_sync"] = time.perf_counter()

        _t_inf = time.perf_counter()
        with self.torchUtils.run_stream(self.stream):
            while self.upscale_model_wrapper is None:
                sleep(1)
            if self.tile_upscaler is not None:
                rects = self.tile_upscaler.plan(image_tensor)
                if rects is None and self._prev_hr is not None:
                    # nothing changed: re-emit the previous HR frame as-is
                    output = self._prev_hr
                else:
                    output = self.tile_upscaler.compose(
                        self.scale, self.upscale_model_wrapper, self._prev_hr, image_tensor
                    )
                    self._prev_hr = output
            elif self.tilesize == 0:
                body = self._int8_body(image_tensor)
                # GPU time of the fp16 engine, measured the same way as the body's: events, previous
                # frame's pair read on the next, nothing synchronised inside a frame.
                import logging as _lgf, os as _osq
                _quietf = _osq.environ.get("RVE_INT8_NO_EVENTS") == "1"
                _prevf = None if _quietf else getattr(self, "_fp16_ev", None)
                if _prevf is not None:
                    self._fp16_ms = getattr(self, "_fp16_ms", []) + [_prevf[0].elapsed_time(_prevf[1])]
                    if len(self._fp16_ms) % 8 == 0:
                        _v = self._fp16_ms[-8:]
                        _lgf.getLogger("RVE").warning(
                            "fp16 engine GPU: %.2f ms/frame (last 8); alloc_retries %d",
                            sum(_v) / len(_v), torch.cuda.memory_stats().get("num_alloc_retries", -1))
                _fs, _fe = torch.cuda.Event(True), torch.cuda.Event(True)
                _fs.record()
                if body is not None:
                    # The body's CUDA graph (`Int8Body.graph_call`) is measured and NOT wired in, and the reason is in
                    # int8-hop-graph.txt: (a) end to end it moves nothing - 33.69 -> 33.68 ms over two interleaved
                    # rounds of 495 frames, because the enqueue overlaps device work and `final-sync` absorbs the
                    # 1.4 ms the host span loses; (b) inside the render it is only correct with the upload prefetch
                    # OFF - with the prefetch on the body's output froze at the 5th call while its input kept
                    # advancing (96-frame ffv1 pair: 96 distinct frames without the prefetch, 4 with it). Wiring that
                    # would be shipping a picture bug for 0.01 ms.
                    output = body(image_tensor)
                else:
                    output = self.upscale_model_wrapper(image_tensor)
                _fe.record()
                self._fp16_ev = (_fs, _fe)
            else:
                output = self.renderTiledImage(image_tensor)

            self._assert_model_geometry(output, path="UpscaleTorch._call_single")

            # Split of the timed region: the engine call, the output Frame's own
            # construction, and the handover. `last_inference_ms` measures the whole block,
            # and the block overlaps Frame construction with the model (the ctor runs while
            # the kernels are still going), so it is *not* the engine time - which is exactly
            # how "the app is 23% slower than the isolated benchmark" got misread (ledger P11).
            # RVE_TRT_SPLIT=1 forces a sync here so the parts are attributable; it costs the
            # overlap, so it is a diagnostic, never a production path.
            _h["model"] = time.perf_counter()
            if _SPLIT_TIMING:
                self.torchUtils.sync_stream(self.stream)
            self.last_model_ms = (time.perf_counter() - _t_inf) * 1000.0
            _t_frame_ctor = time.perf_counter()
            retFrame = Frame(self.backend, self.videoWidth * self.scale, self.videoHeight * self.scale, device=device, gpu_id=gpu_id, hdr_mode=self.hdr_mode, dtype=dtype,
                             high_bitdepth=self.high_bitdepth)
            # 10-bit output hands ffmpeg ready-made yuv420p10le instead of RGB (HDR included, with the HDR matrix)
            retFrame.pts = image_pts      # the source frame's own time, captured before `del image`
            retFrame.yuv10_output = bool(self.high_bitdepth) and self._pack_yuv()
            retFrame.yuv10_matrix = self._pipe_matrix()
            retFrame.yuv8_output = self.yuv8_output
            retFrame.yuv8_matrix = self._pipe_matrix8()
            retFrame.yuv10_format = self.pipe_pixel_format
            
            retFrame.set_frame_tensor(output, sync=False)
            self.last_frame_ms = (time.perf_counter() - _t_frame_ctor) * 1000.0
            _h["frame"] = time.perf_counter()
        
        self.torchUtils.sync_stream(self.stream)
        # measured after the sync: the model runs async on its stream, so a timer taken at
        # enqueue time only measures the launch (~1.8 ms, not the 35 ms of work)
        self.last_inference_ms = (time.perf_counter() - _t_inf) * 1000.0
        _h["end"] = time.perf_counter()
        self._htl = getattr(self, "_htl", 0) + 1
        if self._htl <= 3 or self._htl % 8 == 0:
            _ms = lambda a, b: (_h[b] - _h[a]) * 1000.0
            _lgt.getLogger("RVE").warning(
                "host timeline: upload %.2f  upload_sync %.2f  model-call %.2f  frame-ctor %.2f  "
                "final-sync %.2f  | total %.2f ms | last_inference_ms %.2f | out dtype %s "
                "shape %s contig %s stride %s",
                _ms("t0", "upload"), _ms("upload", "upload_sync"), _ms("upload_sync", "model"),
                _ms("model", "frame"), _ms("frame", "end"), (_h["end"] - _h["t0"]) * 1000.0,
                getattr(self, "last_inference_ms", -1.0),
                getattr(retFrame, "_tensor", None).dtype if getattr(retFrame, "_tensor", None) is not None else None,
                tuple(getattr(retFrame, "_tensor", None).shape) if getattr(retFrame, "_tensor", None) is not None else None,
                getattr(retFrame, "_tensor", None).is_contiguous() if getattr(retFrame, "_tensor", None) is not None else None,
                getattr(retFrame, "_tensor", None).stride() if getattr(retFrame, "_tensor", None) is not None else None)
        return retFrame
 
    def _int8_body(self, frame=None):
        """The int8 body for this render, or None. Built, calibrated and certified once, then reused."""
        import logging
        log = logging.getLogger("RVE").warning
        if getattr(self, "_int8_done", False):
            return getattr(self, "_int8_live", None)
        self._int8_done = True
        import os
        if str(os.environ.get("RVE_INT8_BODY", "auto")).lower() == "off":
            log("int8: disabled by RVE_INT8_BODY=off - the fp16 engine runs")
            return None
        log("int8: start (tilesize=%s, tile_upscaler=%s, int8Fit=%s)",
            getattr(self, "tilesize", "?"), getattr(self, "tile_upscaler", None) is not None,
            getattr(self, "int8Fit", "<unset>"))
        body = None
        if str(getattr(self, "int8Fit", "")) == "int8":
            wrapper = getattr(self, "upscale_model_wrapper", None)
            model = wrapper.get_model() if wrapper is not None and hasattr(wrapper, "get_model") else None
            log("int8: wrapper=%s model=%s", type(wrapper).__name__ if wrapper else None,
                type(model).__name__ if model is not None else None)
            if model is not None:
                try:
                    from .Int8Body import Int8Body
                    body = Int8Body(model)
                    # The tail may write the pipe payload itself (RVE_TAIL_YUV), but only when the pipe
                    # really carries 8-bit yuv420p. Two conditions, both from the pipe decision and not
                    # from the bit depth alone: `yuv8_output` (the packer's own flag) and the format the
                    # writer was told. On an rgb24 pipe - HDR, 10-bit, or an 8-bit source that declares a
                    # non-bt709 matrix, where the app deliberately keeps rgb24 so ffmpeg uses the source's
                    # matrix - the body must keep returning RGB.
                    body.out_yuv = bool(getattr(body, "tail_yuv", False) and self.yuv8_output
                                        and self.pipe_pixel_format == "yuv420p")
                    # The 10-bit sibling: only when the pipe really carries planar yuv420p10le and the
                    # packer's default chroma siting (avg over the 2x2 block) is the one the tail kernel
                    # implements. A non-default RVE_YUV10_CHROMA keeps the RGB tail so the packer applies
                    # the requested siting instead of silently ignoring it.
                    body.out_yuv10 = bool(
                        getattr(body, "tail_yuv10", False)
                        and pipe_is_yuv10(self.high_bitdepth, self.pipe_pixel_format)
                        and str(os.environ.get("RVE_YUV10_CHROMA", "avg")).lower() == "avg")
                    body.yuv10_matrix = self._pipe_matrix() if body.out_yuv10 else None
                    body.yuv8_matrix = self._pipe_matrix8() if body.out_yuv else "bt709"
                    # Log the DECISION, not the flag. With RVE_TAIL_YUV=1 by default, a gate that refuses
                    # silently makes an A/B on 10-bit material read two identical arms - and the honest
                    # conclusion from that is "the optimisation does nothing", which is wrong.
                    log("int8 tail output: %s (RVE_TAIL_YUV=%s -> tail_yuv=%s, yuv8_output=%s, pipe=%s, "
                        "matrix8=%s; RVE_TAIL_YUV10=%s -> tail_yuv10=%s, out_yuv10=%s, matrix=%s)",
                        "yuv420p payload" if body.out_yuv else
                        ("yuv420p10le payload" if body.out_yuv10 else "fp16 RGB tensor"),
                        os.environ.get("RVE_TAIL_YUV", "1"), getattr(body, "tail_yuv", None),
                        self.yuv8_output, self.pipe_pixel_format, body.yuv8_matrix,
                        os.environ.get("RVE_TAIL_YUV10", "1"), getattr(body, "tail_yuv10", None),
                        body.out_yuv10, body.yuv10_matrix)
                    log("int8: built (supports=%s)", Int8Body.supports(model))
                except Exception as error:  # noqa: BLE001
                    log("int8: build failed (%s)", error)
        else:
            log("int8: verdict is not int8, fp16 engine runs")
        if body is None:
            return None
        self._int8_frame = frame
        try:
            if frame is not None:
                pixels = int(frame.shape[-2]) * int(frame.shape[-1])
                if pixels > 2_500_000:
                    log("int8: refused at %dx%d (measured 0.77x at 4K against 0.96x at 1080p)",
                        frame.shape[-1], frame.shape[-2])
                    return None
        except Exception:  # noqa: BLE001
            pass
        try:
            # CALIBRATION FRAMES OR NOTHING. A body built before the probe hands its spread sample over
            # calibrates on a single frame - measured 20x worse on composition (0.116% against 0.006%) and
            # 0.566% against 0.050% on sample. That is not hypothetical: the certificate's engine reference
            # calls the upscaler, which builds the body DURING the probe, i.e. before `int8Frames` exists
            # (found 2026-11-19, harness/docs/wsp/verified/int8-calibration-ordering.txt). Refusing to build here is
            # what makes the spread sample mandatory instead of best-effort.
            if getattr(self, "int8Frames", None) is None:
                log("int8: no calibration frames yet - the body is built on a later frame, with the "
                    "probe's spread sample (a single-frame calibration is 20x worse on composition)")
                return None
            _frames = self.int8Frames
            if not getattr(self, "_calib_shape_logged", False):
                self._calib_shape_logged = True
                _f0 = _frames[0] if _frames else None
                log("int8 calibration frames: %d x shape %s dtype %s device %s | render frame shape %s dtype %s "
                    "device %s", len(_frames), tuple(_f0.shape) if _f0 is not None else None,
                    getattr(_f0, "dtype", None), getattr(_f0, "device", None),
                    tuple(frame.shape) if frame is not None else None,
                    getattr(frame, "dtype", None), getattr(frame, "device", None))
            # THE GRID PICK (RVE_INT8_GRID_K=auto): choose K on a slice of the calibration frames and keep the
            # certificate on another slice, because picking on the frames you certify on makes the gate pass by
            # construction. The guard (x2 over K=2) is what stops it chasing noise on a handful of frames.
            # The calibration is split, not repeated: calibrating on all 24 and then again on 18 cost 4.8 s of
            # eager forwards (measured: start-up 39.84 s against 33.08 without the pick).
            if getattr(body, "grid_auto", False) and len(_frames) >= 8:
                hold = list(_frames[3::4])
                body.calibrate([f for i, f in enumerate(_frames) if i % 4 != 3])
            else:
                body.calibrate(_frames)
            if getattr(body, "grid_auto", False) and len(_frames) >= 8:
                try:
                    _k, _scores = body.pick_grid_k(hold)
                    log("int8 grid PICKED K=%g%s (scores %s; guard x2 over K=2, chosen on %d frames, "
                        "certificate on another slice; build %.2f s, score %.2f s)", _k,
                        " (K=2 already clean, sweep skipped)" if getattr(body, "_pick_skipped", False) else "",
                        {f"K={k:g}": round(v, 4) for k, v in sorted(_scores.items())}, len(hold),
                        *getattr(body, "_pick_timing", (0.0, 0.0)))
                except Exception as error:  # noqa: BLE001 - never let the pick cost a render
                    log("int8 grid pick failed (%s); keeping K=%g", error, getattr(body, "grid_k", 2.0))
            share, ok = body.certify(frame)
            # n=1 and a gross gate: this is a coverage sanity check, not a picture verdict. The wording
            # says so, because the old line printed a percentage under the acceptance bar and read as a
            # certificate (rve-body-first-frame-certificate-2026-11-19).
            from .Int8Body import FIRST_FRAME_SANITY
            if ok:
                log("int8 body first-frame sanity: %.5f%% of pixels >8 levels against the fp16 model "
                    "(n=1, gross gate %.1f%%; NOT an acceptance number - the picture is judged on renders)",
                    share, FIRST_FRAME_SANITY)
            else:
                log("int8 body first-frame sanity FAILED: %.5f%% of pixels >8 levels against the fp16 "
                    "model (gross gate %.1f%%) - the quantiser's grid does not cover this frame at this "
                    "resolution; fp16 engine runs", share, FIRST_FRAME_SANITY)
            if not ok:
                return None
            self._int8_live = body
            return body
        except Exception as error:  # noqa: BLE001 - never let this cost a render
            log("int8 body refused to start (%s); fp16 engine runs", error)
            return None

    def getScale(self):
        return self.upscale_model_wrapper.get_scale()

    @torch.inference_mode()
    def renderTiledImage(
        self,
        img: torch.Tensor,
    ) -> torch.Tensor:
        scale = self.scale
        tile = self.tile
        tile_pad = self.tile_pad

        batch, channel, height, width = img.shape
        output_shape = (batch, channel, height * scale, width * scale)

        # start with black image
        output = img.new_zeros(output_shape).to(device=self.device, dtype=self.dtype)

        tiles_x = math.ceil(width / tile[0])
        tiles_y = math.ceil(height / tile[1])

        # loop over all tiles
        for y in range(tiles_y):
            for x in range(tiles_x):
                # extract tile from input image
                ofs_x = x * tile[0]
                ofs_y = y * tile[1]

                # input tile area on total image
                input_start_x = ofs_x
                input_end_x = min(ofs_x + tile[0], width)
                input_start_y = ofs_y
                input_end_y = min(ofs_y + tile[1], height)

                # input tile area on total image with padding
                input_start_x_pad = max(input_start_x - tile_pad, 0)
                input_end_x_pad = min(input_end_x + tile_pad, width)
                input_start_y_pad = max(input_start_y - tile_pad, 0)
                input_end_y_pad = min(input_end_y + tile_pad, height)

                # input tile dimensions
                input_tile_width = input_end_x - input_start_x
                input_tile_height = input_end_y - input_start_y

                input_tile = img[
                    :,
                    :,
                    input_start_y_pad:input_end_y_pad,
                    input_start_x_pad:input_end_x_pad,
                ].to(device=self.device, dtype=self.dtype)

                h, w = input_tile.shape[2:]
                input_tile = F.pad(
                    input_tile, (0, self.pad_w - w, 0, self.pad_h - h), "replicate"
                )

                # process tile
                output_tile = self.upscale_model_wrapper(
                    input_tile
                )
                # the crop below silently shrinks a tile whose stride is not `scale`, and the pasted
                # picture is then a mosaic of one scale on a canvas of another
                self._assert_model_geometry(
                    output_tile,
                    expected=(int(input_tile.shape[-2]) * int(scale),
                              int(input_tile.shape[-1]) * int(scale)),
                    path="UpscaleTorch.renderTiledImage")

                output_tile = output_tile[:, :, : h * scale, : w * scale]

                # output tile area on total image
                output_start_x = input_start_x * scale
                output_end_x = input_end_x * scale
                output_start_y = input_start_y * scale
                output_end_y = input_end_y * scale

                # output tile area without padding
                output_start_x_tile = (input_start_x - input_start_x_pad) * scale
                output_end_x_tile = output_start_x_tile + input_tile_width * scale
                output_start_y_tile = (input_start_y - input_start_y_pad) * scale
                output_end_y_tile = output_start_y_tile + input_tile_height * scale

                # put tile into output image
                output[
                    :, :, output_start_y:output_end_y, output_start_x:output_end_x
                ] = output_tile[
                    :,
                    :,
                    output_start_y_tile:output_end_y_tile,
                    output_start_x_tile:output_end_x_tile,
                ]

        return output