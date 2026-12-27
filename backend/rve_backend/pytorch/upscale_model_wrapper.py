import math
import os

import torch
import torch.nn.functional as F
from ..utils.util import log
from .torch_utils import TorchUtils
HEAD_PAD_MULTIPLE = 8
# Frames are small on purpose: the stride is a property of the graph, not of the frame, and 64 is the
# size `__test_model_precision` already forwards through every model this wrapper loads.
# `RVE_MODEL_SCALE_PROBE=0` turns the probe off, which leaves the scale DECLARED by the descriptor
# (logged as such) - the control arm for "should the probe run".
PROBE_SIZE = 64


class ScaleMismatch(ValueError):
    """The scale a model claims and the scale its own forward pass emits disagree.

    Named so a caller can tell this apart from a malformed descriptor: the two cases want different
    fixes, and this one is never resolved by guessing.
    """


def resolve_scale(descriptor_scale, probed_scale, model_path="<unknown>"):
    """The one scale the writer and the model must agree on.

    `descriptor_scale` is what the model CLAIMS - a spandrel descriptor, a file name, a family default
    in this file. `probed_scale` is what a forward pass on the loaded model MEASURED, or None when no
    probe could run (no weights, no torch, or `RVE_MODEL_SCALE_PROBE=0`).

    Returns the agreed scale as an int:
      * both known and equal -> that scale;
      * the probe is None -> the descriptor's number (the caller must say it is declared, not observed);
      * the descriptor is None -> the measured number;
      * both known and different -> nothing. See the raise below.

    Raises `ScaleMismatch` (a `ValueError`) when both numbers are known and differ, naming both and the
    model path. This is the defect measured 2026-11-23 on `4xNomos8k_span_otf_weak_no_update_params.pth`:
    the descriptor said 4x and every 160x120 frame came back 320x240, so `RenderVideo` sized the output
    from one number while the frames arrived at the other - a lie that survives until a resize dies in
    the render thread, where nobody is looking.
    """
    declared = None if descriptor_scale is None else int(descriptor_scale)
    probed = None if probed_scale is None else int(probed_scale)
    for name, value in (("descriptor", declared), ("probe", probed)):
        if value is not None and value < 1:
            raise ScaleMismatch(f"{name} scale for {model_path} must be >= 1, got {value}")
    if declared is None and probed is None:
        raise ScaleMismatch(
            f"no scale for {model_path}: the descriptor has none and the probe did not run, so nothing "
            f"here can say how large a frame this model returns")
    if declared is None:
        return probed
    if probed is None or probed == declared:
        return declared
    raise ScaleMismatch(
        f"model scale disagreement for {model_path}: the descriptor declares {declared}x and the model's "
        f"own forward pass emits {probed}x. Refusing to pick one silently: the writer sizes the output "
        f"from one of these numbers while every frame arrives at the other, which is a cropped picture "
        f"or a reshape failure in the render thread - not an error anyone sees")


def resolve_loaded_scale(descriptor_scale, probed_scale, model_path="<unknown>", *,
                         probe_error=None, emit=log):
    """Settle a loaded model's scale, and say in one line which number won and why.

    `resolve_scale` answers "do these agree"; this is the loader's policy on top of it, kept pure so
    the decision is testable without torch:

      * a measurement is used whenever it exists, and a disagreement is logged with the refusal's own
        words - a forward pass on the loaded model is what its frames do, the descriptor is a claim
        about them (measured: a file named `4x...` whose frames were 2x);
      * with no measurement the descriptor is used and the line says DECLARED, not observed, with the
        reason - never silent, because that is the state every earlier version of this file was in.

    `emit` is the log sink (the app's `log`, or a list in a test); it receives one to three lines.
    """
    probed = None if probed_scale is None else int(probed_scale)
    if probed is None:
        scale = resolve_scale(descriptor_scale, None, model_path)
        emit(f"model scale: {scale}x DECLARED by the descriptor, not observed ({probe_error or 'no probe'}); "
             f"the writer sizes the output from it")
        return scale
    try:
        scale = resolve_scale(descriptor_scale, probed, model_path)
    except ScaleMismatch as mismatch:
        emit(str(mismatch))
        emit(f"model scale: using the MEASURED {probed}x for this render (a forward pass on the loaded "
             f"model is what its frames do; the descriptor is a claim about them)")
        return probed
    emit(f"model scale: {scale}x (descriptor and the model's own forward pass agree)")
    return scale


def tspan_scale_from_state_dict(state_dict, out_channels=(3, 1, 4)):
    """The stride a TemporalSPAN checkpoint encodes in its own upsampler weights, or None.

    `pixelshuffle_block` closes the architecture with `conv(feature -> out_ch * scale**2)` followed by
    `PixelShuffle(scale)`, so the first upsampler convolution's output channel count is
    `out_ch * scale * scale` - the same rule spandrel applies to the spatial SPAN family
    (`spandrel/architectures/SPAN/__init__.py: get_scale_and_output_channels`). Reading it from the
    checkpoint is what makes the number the model's own; the loader used to hardcode 2 here, which is
    right for the 2x checkpoints this branch was written for and a lie for any other file. The probe
    forward then confirms the stride of the model actually built.

    Needs only `shape[0]` of `upsampler.0.weight`, so it runs on a real state dict or a stand-in.
    """
    try:
        weight = state_dict["upsampler.0.weight"]
    except (KeyError, TypeError):
        return None
    try:
        channels = int(getattr(weight, "shape")[0])
    except (AttributeError, IndexError, TypeError):
        return None
    if channels < 1:
        return None
    for out in out_channels:
        if channels % out:
            continue
        root = math.isqrt(channels // out)
        if root >= 1 and root * root * out == channels:
            return root
    return None


class PadInputConv(torch.nn.Module):
    """A convolution that zero-pads its input to the channel count it was widened to.

    The padding has to live *inside* the head, not in front of the model: these networks add an
    upsampled copy of their own input to their output (`SRVGGNetCompact.forward`), so an 8-channel
    input reaches that residual as an 8-channel tensor against a 3-channel output and the forward
    fails. Padding here leaves the model's input - and therefore its residual - at 3 channels while
    the head convolution sees a shape the engine can fuse.

    Measured on the compact 2x model (ledger E19): the head is the only 3-channel convolution, and at
    C=3 TensorRT does not put it into its myelin pattern compiler at all - it builds as a plain
    convolution plus a separate pointwise pass for its PReLU, 57.51 ms for the frame. Padded to 8
    channels (fp16 tensor cores want C % 8 == 0) the whole head block becomes one fused
    `__myl_CorrMulLtSele` kernel and the frame takes 54.15 ms, i.e. -5.8%, with a picture that differs
    by 0.000% of pixels above 8 levels and 78.69 dB. The pad op folds away - the engine has no kernel
    for it - and the engine's input stays 3-channel, so nothing outside the engine changes.
    """

    def __init__(self, conv: torch.nn.Conv2d, extra: int):
        super().__init__()
        self.conv = conv
        self.extra = int(extra)

    @property
    def weight(self):
        return self.conv.weight

    @property
    def bias(self):
        return self.conv.bias

    @property
    def in_channels(self):
        return self.conv.in_channels - self.extra

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.extra:
            # `torch.cat` with a zero tensor, NOT `F.pad`. Both are the same function, but
            # `aten.constant_pad_nd` has no converter in torch_tensorrt's dynamo path, so the node
            # falls back to torch and splits the engine into a TRT sub-graph either side of a torch
            # op: measured on the shipping model that is 26.76 ms/frame of engine time against 16.07
            # unpadded, i.e. the padding's 5.8% turns into a 67% regression. With `cat` (an
            # IConcatenationLayer) the same graph measures 15.43 ms - 4.0% better than unpadded,
            # which is what 5.8% of a 67.6%-of-the-frame engine must give. See ledger E23.
            zeros = torch.zeros((x.shape[0], self.extra, x.shape[2], x.shape[3]),
                                dtype=x.dtype, device=x.device)
            x = torch.cat((x, zeros), dim=1)
        return self.conv(x)


def pad_head_channels(model: torch.nn.Module, multiple: int = HEAD_PAD_MULTIPLE):
    """Widen the first convolution to a multiple of `multiple` input channels and pad behind it.

    Returns ``(model, extra)``; ``extra`` is 0 when nothing was done, which is also the signal the
    engine cache key uses. Only a group-1 convolution with ``0 < in_channels % multiple`` is touched,
    and only in the spandrel path (the other loaders shape their inputs themselves).
    """
    # ON by default, RVE_NO_HEAD_PAD=1 disables it. Measured through this app's own build path,
    # interleaved, three rounds, engines cached (ledger E19/E23):
    #
    #   no padding   11.79 s wall / 16.18 ms engine
    #   padded       11.44 s wall / 15.61 ms engine     (-3.0% wall, -3.5% engine, 3/3 rounds)
    #
    # with the picture differing by 0.012% of pixels above 8 levels at the worst frame. It applies
    # only to a plain 3-channel head, and a 32x32 probe forward reverts it for anything it breaks
    # (the SPAN family fuses its 3x3 and 1x1 weights, so widening one branch breaks the sum).
    if os.environ.get("RVE_NO_HEAD_PAD", "0") == "1":
        return model, 0
    first = None
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            first = (name, module)
            break
    if first is None:
        return model, 0
    name, conv = first
    channels = conv.in_channels
    # Only the case that was measured: a plain 3-channel head. A 12-channel head (a multi-frame
    # model) or an already aligned one is left alone.
    if channels != 3 or conv.groups != 1:
        return model, 0
    parent_path, _, attr = name.rpartition(".")
    parent = model.get_submodule(parent_path) if parent_path else model
    # A re-parameterised head (RTMoSR's RepConv) keeps parallel 3-channel branches and
    # fuses them in train(False); widening only one branch breaks the fusion on eval().
    if callable(getattr(parent, "fuse", None)):
        log(f"head padding skipped for {name}: {type(parent).__name__} fuses parallel branches on eval")
        return model, 0
    # SPAN/SPANPlus's Conv3XC keeps a dead 1x1 `sk` branch and materialises the executed
    # 3x3 `eval_conv` from `conv` + `sk`. Widening only `sk` either breaks the fold or
    # pads a branch the eval graph never runs (a false `headpad` tag in the engine key).
    if callable(getattr(parent, "update_params", None)) or isinstance(
            getattr(parent, "eval_conv", None), torch.nn.Conv2d):
        log(f"head padding skipped for {name}: {type(parent).__name__} folds its branches "
            f"into eval_conv on eval; the selected convolution is not the executed head")
        return model, 0
    extra = multiple - channels % multiple
    weight = conv.weight.data
    widened = torch.nn.Conv2d(
        channels + extra, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
        conv.dilation, conv.groups, bias=conv.bias is not None,
        padding_mode=conv.padding_mode)
    with torch.no_grad():
        widened.weight.zero_()
        widened.weight[:, :channels].copy_(weight)
        if conv.bias is not None:
            widened.bias.copy_(conv.bias)
    widened = widened.to(device=weight.device, dtype=weight.dtype)
    original = conv
    setattr(parent, attr, PadInputConv(widened, extra))
    # Verify on a tiny probe before anyone renders with it. Two structures break the idea and neither
    # is detectable by inspection: SPAN's head is a Conv3XC that concatenates its 3x3 and 1x1 weights
    # (`torch.cat` along the channel axis), so widening one branch makes the pair 8 against 3, and any
    # model that adds a copy of its input to its output sees 8 channels against 3. Ten of the 78
    # models in the user's collection are one of those; reverting here costs a 32x32 forward.
    try:
        with torch.no_grad():
            model(torch.zeros(1, channels, 32, 32, dtype=widened.weight.dtype,
                              device=widened.weight.device))
    except Exception as error:
        setattr(parent, attr, original)
        log(f"head padding skipped for {name}: {type(error).__name__}: "
            f"{str(error).splitlines()[0][:90]}")
        return model, 0
    log(f"head convolution {name}: {channels} input channels -> {channels + extra} "
        f"(zeros, padded inside the head so the model's own residual keeps its 3 channels), "
        f"so the engine can fuse it with its PReLU")
    return model, extra


class UpscaleModelWrapper:
    def __init__(self, model_path: torch.nn.Module, device: torch.device, precision: torch.dtype):
        self.__model_path = model_path
        self.__device = device
        self.__precision = precision
        self.__dummy_input_pre_channels = None
        self.__channels = 3
        self.__head_pad = 0
        self.__inference_mode = None
        self.__arch_name = None
        self.__supports_half = True
        self.load_model()
        # Spandrel hands back train-mode modules and nothing here ever switched them off:
        # harmless for the LayerNorm-only architectures, fatal for DAT, whose BatchNorm2d
        # layers refuse a 1x1 feature map in train mode ("Expected more than 1 value per
        # channel when training") - the precision probe at 64x64 died there and the wrapper
        # never constructed. Inference is eval; say so once, here.
        self.__model.eval()
        self.set_precision(self.__precision)
        self.__test_model_precision()

    @classmethod
    def from_fastpath_metadata(cls, metadata, device: torch.device, precision: torch.dtype,
                               engine=None) -> "UpscaleModelWrapper":
        """Metadata-backed runtime shell for a verified TensorRT cache hit.

        No weights are loaded: no ``ModelLoader``, no ``torch.load``, no head padding and
        no scale/precision probe. All model-derived facts come from the schema-1 metadata
        recorded when the cached engine was built; ``load_model(engine)`` binds the engine
        through the same inference-helper selection as a full wrapper.
        """
        wrapper = cls.__new__(cls)
        wrapper.__model_path = metadata["model_fingerprint"]["basename"]
        wrapper.__device = device
        wrapper.__precision = precision
        wrapper.__channels = int(metadata["input_channels"])
        wrapper.__head_pad = int(metadata["headpad"])
        wrapper.__inference_mode = metadata["inference_mode"]
        wrapper.__dummy_input_pre_channels = (
            [3] if metadata["inference_mode"] == "animesr"
            else ([1, 5] if metadata["inference_mode"] == "tspan" else [1])
        )
        wrapper.__arch_name = metadata["arch_name"]
        wrapper.__param_count = int(metadata["param_count"])
        wrapper.__supports_half = True
        wrapper.__scale = int(metadata["model_scale"])
        wrapper.__model = None
        wrapper._fastpath_shell = True
        if engine is not None:
            wrapper.load_model(engine)
        return wrapper

    def is_fastpath_shell(self) -> bool:
        """True when this wrapper is metadata-backed and holds no model weights."""
        return bool(getattr(self, "_fastpath_shell", False))

    def set_precision(self, precision: torch.dtype):
        if precision == torch.float16 and not self.__supports_half:
            log("Model declares supports_half=False (spandrel descriptor); using float32 "
                "instead of float16 for numerical stability")
            precision = torch.float32
        self.__precision = precision
        if self.__model is not None:
            self.__model.to(self.__device, dtype=precision)

    def get_precision(self) -> torch.dtype:
        return self.__precision

    def get_model(self):
        if self.is_fastpath_shell():
            log("trt cache fastpath: model weights are not loaded in the metadata-backed wrapper")
            return None
        return self.__model

    def get_arch_name(self):
        """The detected architecture name (spandrel descriptor, or the fallback loader's).

        The level adapter keys its automatic choice on this; None only if a future loader
        forgets to record one, which the adapter treats as an unknown architecture.
        """
        return self.__arch_name

    def get_inference_mode(self):
        """The helper family that owns the model's forward (spandrel/animesr/tspan)."""
        return self.__inference_mode

    def get_input_channels(self) -> int:
        """Channels of the tensor passed to the inference helper."""
        return int(self.__channels)

    def get_param_count(self) -> int:
        """Parameters in the loaded graph - the level adapter's config-size signal."""
        if self.is_fastpath_shell():
            return self.__param_count
        return sum(p.numel() for p in self.__model.parameters())
    
    def get_scale(self):
        return self.__scale

    def get_head_pad(self) -> int:
        """Channels of zero padding applied to the head convolution (0 = untouched)."""
        return int(self.__head_pad or 0)

    def __make_inference_helper(self):
        """A helper for a probe forward - never the render's own (the temporal ones cache frames)."""
        if self.__inference_mode == 'animesr':
            from .VSRArchs.AnimeSR.vsr_inference_helper import AnimeSRInferenceHelper
            return AnimeSRInferenceHelper(model=self.__model, scale=self.__scale)
        if self.__inference_mode == 'tspan':
            from .VSRArchs.TSPAN.vsr_inference_helper import TemporalSPANInferenceHelper
            return TemporalSPANInferenceHelper(model=self.__model, scale=self.__scale)
        return self.__model

    def __probe_scale(self, size: int = PROBE_SIZE):
        """Measure the stride of the frames this wrapper will emit, by emitting one.

        The probe goes through a helper built for it: `TemporalSPANInferenceHelper` caches five frames
        and the probe's zeros must not enter the first real frame. It runs on the model's own device
        and dtype (so it works before `set_precision`), and it measures the HELPER's output - the unit
        the render actually calls - not the raw graph, because that is what the writer will receive.

        Raises on an output that is not a whole stride; the caller turns that into "declared, not
        observed" rather than a load failure.
        """
        helper = self.__make_inference_helper()
        parameter = next(iter(self.__model.parameters()), None)
        dtype = parameter.dtype if parameter is not None else torch.float32
        device = parameter.device if parameter is not None else self.__device
        sample = torch.zeros(1, self.__channels, size, size, dtype=dtype, device=device)
        # no_grad, not inference_mode: the first forward can materialise lazy folded
        # weights (SPAN/SPANPlus Conv3XC); under inference_mode those become inference
        # tensors that torch.export later refuses to save.
        with torch.no_grad():
            output = helper(sample)
        height, width = int(output.shape[-2]), int(output.shape[-1])
        if width % size or height % size:
            raise ValueError(f"a {width}x{height} output from a {size}x{size} probe is not a whole stride")
        if width // size != height // size:
            raise ValueError(f"a {width}x{height} output from a {size}x{size} probe scales the axes "
                             f"differently")
        return width // size

    def __resolve_scale(self, declared_scale):
        """Settle `self.__scale` from the loaded model, and log which number won."""
        probed, probe_error = None, None
        if os.environ.get("RVE_MODEL_SCALE_PROBE", "1") == "0":
            probe_error = "RVE_MODEL_SCALE_PROBE=0"
        else:
            try:
                probed = self.__probe_scale()
            except Exception as error:  # noqa: BLE001 - a probe that cannot run must not cost the model
                probe_error = f"{type(error).__name__}: {str(error).splitlines()[0][:120]}"
        return resolve_loaded_scale(declared_scale, probed, self.__model_path, probe_error=probe_error)

    def load_state_dict(self, state_dict):
        if self.is_fastpath_shell():
            raise RuntimeError("metadata-backed fastpath wrapper has no weights to load")
        self.__model.load_state_dict(state_dict)

    def __test_inference(self, test_input:torch.Tensor):
        # A forward probe under no_grad, never inference_mode: loading a state dict or a
        # model module/parameter state inside inference_mode leaves inference tensors that
        # torch.export cannot save. That the probe used to reload the state dict to "fix
        # span" is obsolete now Conv3XC materialises its folded eval weights explicitly
        # and never mutates parameters during an eval forward.
        model = self.inference_helper
        with torch.no_grad():
            model(test_input)
            output = model(test_input)
        # The temporal helpers cache the probe frames; clear them so the first real frame
        # is not rendered against probe input (the old reload reset this via state_dict()).
        frame_cache = getattr(model, "frame_cache", None)
        if frame_cache is not None:
            frame_cache.clear()
        TorchUtils.clear_cache()
        del model

    def __test_model_precision(self):
        test_input = torch.randn(1, 3, 64, 64).to(self.__device, dtype=self.__precision)
        with torch.no_grad():
            try:
                self.__test_inference(test_input)
            except Exception as e:
                log(f"Model precision {self.__precision} not supported, falling back to float32: {e}")
                self.set_precision(torch.float32)
                # The probe input was minted at the requested precision; without recreating it
                # the fallback probe compares an fp16 input against fp32 weights and dies on the
                # dtype mismatch instead of answering whether fp32 works (DAT hit exactly this).
                self.__test_inference(
                    torch.randn(1, 3, 64, 64).to(self.__device, dtype=torch.float32))
    
    def get_dummy_input(self, width: int, height: int) -> torch.Tensor:
        assert self.__dummy_input_pre_channels is not None, "Dummy input pre channels not set."
        dummy_input = self.__dummy_input_pre_channels.copy()
        dummy_input.append(self.__channels)
        dummy_input.append(height)
        dummy_input.append(width)
        return torch.zeros(dummy_input, dtype=self.__precision, device=self.__device)
    
    def load_model(self, model=None) -> torch.nn.Module:
        if not model:
            if self.is_fastpath_shell():
                raise RuntimeError("metadata-backed fastpath wrapper cannot load model weights")
            from .spandrel import ModelLoader, ImageModelDescriptor, UnsupportedModelError
            try:
                model = ModelLoader().load_from_file(self.__model_path)
                assert isinstance(model, ImageModelDescriptor)
                # what the descriptor claims; the probe below is what the model does
                self.__scale = model.scale
                self.__arch_name = model.architecture.name
                self.__supports_half = bool(getattr(model, "supports_half", True))
                model = model.model
                self.__model = model
                # eval BEFORE the head-padding and scale probes: DAT carries BatchNorm2d
                # layers that raise on a 1x1 training probe, so both probes used to be
                # skipped/answered by the descriptor instead of the model itself.
                self.__model.eval()
                self.__model, self.__head_pad = pad_head_channels(self.__model)
                self.inference_helper = self.__model
                self.__dummy_input_pre_channels = [1]
                self.__inference_mode = 'spandrel'
                self.__scale = self.__resolve_scale(self.__scale)

            except (UnsupportedModelError) as e:
                try:
                    from .VSRArchs.AnimeSR.animesr_arch import AnimeSR
                    from .VSRArchs.AnimeSR.vsr_inference_helper import AnimeSRInferenceHelper
                    model = AnimeSR()
                    # dummy attributes
                    self.__arch_name = "AnimeSR"
                    self.__scale = 4
                    state_dict = torch.load(self.__model_path, map_location=self.__device)
                    model.load_state_dict(state_dict=state_dict)
                    self.__model = model.to(self.__device, dtype=self.__precision)
                    self.__model.eval()
                    self.inference_helper = AnimeSRInferenceHelper(model=self.__model, scale=self.__scale)
                    self.__dummy_input_pre_channels = [3]
                    self.__inference_mode = 'animesr'
                    self.__scale = self.__resolve_scale(self.__scale)
                except Exception as e:
                    try:
                        state_dict = torch.load(self.__model_path, map_location=self.__device)
                        payload = state_dict['params_ema']
                        # The stride comes from the checkpoint's upsampler weights (see
                        # tspan_scale_from_state_dict); 2 is only the construction default for a
                        # checkpoint that does not carry them, and the probe below decides.
                        self.__arch_name = "TemporalSPAN"
                        self.__scale = tspan_scale_from_state_dict(payload) or 2
                        self.__dummy_input_pre_channels = [1, 5,]
                        from .VSRArchs.TSPAN.tspan import TemporalSPAN
                        from .VSRArchs.TSPAN.vsr_inference_helper import TemporalSPANInferenceHelper
                        model = TemporalSPAN(upscale=self.__scale)
                        model.load_state_dict(state_dict=payload, strict=False)
                        self.__model = model.to(self.__device, dtype=self.__precision)
                        self.__model.eval()
                        self.inference_helper = TemporalSPANInferenceHelper(model=self.__model, scale=self.__scale)
                        self.__inference_mode = 'tspan'
                        self.__scale = self.__resolve_scale(self.__scale)
                    except Exception as e:
                        log(f"Model at {self.__model_path} is not supported: {e}")
                        raise e
        else:
            if self.__inference_mode == 'spandrel':
                self.inference_helper = model
            elif self.__inference_mode == 'animesr':
                from .VSRArchs.AnimeSR.vsr_inference_helper import AnimeSRInferenceHelper
                self.inference_helper = AnimeSRInferenceHelper(model=model, scale=self.__scale)
            elif self.__inference_mode == 'tspan':
                from .VSRArchs.TSPAN.vsr_inference_helper import TemporalSPANInferenceHelper
                self.inference_helper = TemporalSPANInferenceHelper(model=model, scale=self.__scale)
    def __call__(self, *args, **kwargs):
        assert self.inference_helper is not None, "Inference helper is not initialized."
        # no .clone(): the caller (UpscaleTorch -> Frame.set_frame_tensor) already copies,
        # and a second full-HR copy costs ~4.6 ms/frame at 4x
        first = args[0] if args else None
        original_dtype = None
        if isinstance(first, torch.Tensor) and first.dtype != self.__precision:
            original_dtype = first.dtype
            args = (first.to(self.__precision),) + args[1:]
        output = self.inference_helper(*args, **kwargs)
        if (original_dtype is not None and isinstance(output, torch.Tensor)
                and output.dtype != original_dtype):
            output = output.to(original_dtype)
        return output