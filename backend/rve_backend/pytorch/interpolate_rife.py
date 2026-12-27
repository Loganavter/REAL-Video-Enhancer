import torch
import torch.nn.functional as F
from typing import Generator

# from backend.rve_backend.pytorch.InterpolateArchs.GIMM import GIMM
from .base_interpolate import BaseInterpolate, DynamicScale
from .InterpolateArchs.detect_interpolate_arch import ArchDetect
from .DRBA.infer import DRBA_RVE
from .torch_utils import TorchUtils
import math
import os
import sys
from ..utils.util import errorAndLog, log
from ..utils.frame import Frame
from time import sleep

torch.set_float32_matmul_precision("medium")
torch.set_grad_enabled(False)

class InterpolateRifeTorch(BaseInterpolate):
    @torch.inference_mode()
    def __init__(
        self,
        modelPath: str,
        ceilInterpolateFactor: int = 2,
        width: int = 1920,
        height: int = 1080,
        device: str = "auto",
        dtype: str = "auto",
        backend: str = "pytorch",
        UHDMode: bool = False,
        ensemble: bool = False,
        dynamicScaledOpticalFlow: bool = False,
        drba:bool = False,
        gpu_id: int = 0,
        # trt options
        trt_optimization_level: int | str = "auto",
        hdr_mode: bool = False,
        trt_static_shape: bool = False,
        preflight: str = "auto",
        preflight_frames: int | None = None,
        trt_flavor: str | None = None,
        profile_path: str | None = None,
        
        *args,
        **kwargs,
    ):

        self.interpolateModel = modelPath
        self.width = width
        self.height = height
        self.device_type = device
        self.device: torch.device = TorchUtils.handle_device(device, gpu_id=gpu_id)
        self.dtype = TorchUtils.handle_precision(dtype)
        self.backend = backend
        if self.backend == "tensorrt" and self.dtype == torch.float16:
            # fp16 RIFE differed between standard and RTX on high-contrast input (0.494% pixels
            # >8 levels on the worst frame vs the 0.1% bar); float32 kept parity at 0.038%,
            # built faster on standard (68s vs 136s) and matched engine size/runtime closely.
            log("RIFE TensorRT uses float32: fp16 diverged between standard and RTX on high-contrast input")
            self.dtype = torch.float32
        self.ceilInterpolateFactor = ceilInterpolateFactor
        self.dynamicScaledOpticalFlow = dynamicScaledOpticalFlow
        
        if width <= 3840 and height <= 3840 and (width > 1920 or height > 1920):
            self.trt_min_shape = ([1920, height] if height < width else [width, 1920]) if width < 1920 or height < 1920 else [1920, 1920]
            self.trt_opt_shape = [3840, 2160]
            self.trt_max_shape = [3840, 3840]
        
        if width <= 1920 and height <= 1920 and (width >= 128 or height >= 128):
            
            self.trt_min_shape = [128, 128]
            self.trt_opt_shape = [1920, 1080]
            self.trt_max_shape = [1920, 1920]
        
        if width > 3840 or height > 3840 and not trt_static_shape:
            log("The video resolution is very large for TensorRT dynamic shape, falling back to static shape")
            trt_static_shape = True

        if width < 128 or height < 128 and not trt_static_shape:
            log("The video resolution is too small for TensorRT dynamic shape, falling back to static shape")
            trt_static_shape = True

        self.trt_static_shape = trt_static_shape
        
        self.CompareNet = None
        self.frame0 = None
        self.encode0 = None
        # set up streams for async processing
        self.scale = 1
        self.ensemble = ensemble
        self.hdr_mode = hdr_mode # used in base interpolate class (ik inheritance is bad leave me alone)

        self.trt_optimization_level = trt_optimization_level
        self.preflight = preflight
        self.preflight_frames = preflight_frames
        self.trt_flavor = trt_flavor
        self.profile_path = profile_path
        self._trt_profile_meta = None
        self.trt_cache_dir = os.path.dirname(
            modelPath
        )  # use the model directory as the cache directory
        self.UHDMode = UHDMode
        if self.UHDMode:
            print("UHD Mode has been depricated for RIFE.", file=sys.stderr) # causes issues with 4k warp.
            self.scale = 1
        
        if drba:
            fps = 24
            self.drba = DRBA_RVE(model_type="rife", model_path="./flownet.pkl", times=ceilInterpolateFactor, dst_fps=fps*ceilInterpolateFactor, fps=fps, scale=1)
        self._load()

    @torch.inference_mode()
    def _load(self):
            

        state_dict = torch.load(
            self.interpolateModel,
            map_location=self.device,
            weights_only=True,
            mmap=True,
        )
        # detect what rife arch to use

        ad = ArchDetect(self.interpolateModel)
        interpolateArch = ad.getArchName()
        _pad = 32
        num_ch_for_encode = 0
        self.encode = None

        match interpolateArch.lower():
            case "rife46":
                from .InterpolateArchs.RIFE.rife46_ifnet import IFNet
            case "rife47":
                from .InterpolateArchs.RIFE.rife47_ifnet import IFNet

                num_ch_for_encode = 4
                self.encode = torch.nn.Sequential(
                    torch.nn.Conv2d(3, 16, 3, 2, 1),
                    torch.nn.ConvTranspose2d(16, 4, 4, 2, 1),
                ).float()
            case "rife413":
                from .InterpolateArchs.RIFE.rife413_ifnet import IFNet, Head

                num_ch_for_encode = 8
                self.encode = Head()
            case "rife420":
                from .InterpolateArchs.RIFE.rife420_ifnet import IFNet, Head

                num_ch_for_encode = 8
                self.encode = Head()
            case "rife421":
                from .InterpolateArchs.RIFE.rife421_ifnet import IFNet, Head

                num_ch_for_encode = 8
                self.encode = Head()
            case "rife422lite":
                from .InterpolateArchs.RIFE.rife422_lite_ifnet import IFNet, Head

                self.encode = Head()
                num_ch_for_encode = 4
            case "rife425":
                from .InterpolateArchs.RIFE.rife425_ifnet import IFNet, Head

                _pad = 64
                num_ch_for_encode = 4
                self.encode = Head()
            case "rife425_heavy":
                from .InterpolateArchs.RIFE.rife425_heavy_ifnet import IFNet, Head
                _pad = 64
                num_ch_for_encode = 16
                self.encode = Head()

            case _:
                errorAndLog("Invalid Interpolation Arch")
                exit()

        # model unspecific setup
        if self.dynamicScaledOpticalFlow:
            tmp = max(
                _pad, int(_pad / 0.25)
            )  # set pad to higher for better dynamic optical scale support
        else:
            tmp = max(_pad, int(_pad / self.scale))

        self.pw = math.ceil(self.width / tmp) * tmp
        self.ph = math.ceil(self.height / tmp) * tmp
        self.padding = (0, self.pw - self.width, 0, self.ph - self.height)
        need_pad = any(p > 0 for p in self.padding)
        self.torchUtils = TorchUtils(
                        width=self.width,
                        height=self.height,
                        hdr_mode=self.hdr_mode,
                        device_type=self.device_type,
                        )
        
        self.stream = self.torchUtils.init_stream()
        self.prepareStream = self.torchUtils.init_stream()
        self.copyStream = self.torchUtils.init_stream()
        self.f2tStream = self.torchUtils.init_stream()

        # caching the timestep tensor in a dict with the timestep as a float for the key

        self.timestepDict = {}
        for n in range(self.ceilInterpolateFactor):
            timestep = n / (self.ceilInterpolateFactor)
            timestep_tens = torch.full(
                (1, 1, self.ph, self.pw),
                timestep,
                dtype=self.dtype,
                device=self.device,
            )
            self.timestepDict[timestep] = timestep_tens
        # rife specific setup

        self.tenFlow_div = torch.tensor(
        [(self.pw - 1.0) / 2.0, (self.ph - 1.0) / 2.0],
            dtype=torch.float32,
            device=self.device,
        )
        tenHorizontal = (
            torch.linspace(-1.0, 1.0, self.pw, dtype=torch.float32, device=self.device)
            .view(1, 1, 1, self.pw)
            .expand(-1, -1, self.ph, -1)
        ).to(dtype=torch.float32, device=self.device)
        tenVertical = (
            torch.linspace(-1.0, 1.0, self.ph, dtype=torch.float32, device=self.device)
            .view(1, 1, self.ph, 1)
            .expand(-1, -1, -1, self.pw)
        ).to(dtype=torch.float32, device=self.device)
        self.backwarp_tenGrid = torch.cat([tenHorizontal, tenVertical], 1)


        self.flownet = IFNet(
            scale=self.scale,
            ensemble=self.ensemble,
        )

        state_dict = {
            k.replace("module.", ""): v
            for k, v in state_dict.items()
            if "module." in k
        }
        head_state_dict = {
            k.replace("encode.", ""): v
            for k, v in state_dict.items()
            if "encode." in k
        }
        if self.encode:
            self.encode.load_state_dict(state_dict=head_state_dict, strict=True)
            self.encode.eval().to(device=self.device, dtype=self.dtype)
        self.flownet.load_state_dict(state_dict=state_dict, strict=False)
        self.flownet.eval().to(device=self.device, dtype=self.dtype)

        if self.dynamicScaledOpticalFlow:
            if self.backend == "tensorrt":
                print(
                    "Dynamic Scaled Optical Flow does not work with TensorRT, disabling",
                    file=sys.stderr,
                )

            elif self.UHDMode:
                print(
                    "Dynamic Scaled Optical Flow does not work with UHD Mode, disabling",
                    file=sys.stderr,
                )
            else:
                from ..utils.ssim import SSIM

                CompareNet = SSIM().to(device=self.device, dtype=self.dtype)
                possible_values = {
                    0.25: 0.25,
                    0.37: 0.5,
                    0.5: 1.0,
                    0.69: 1.5,
                    1.0: 2.0,
                }  # closest_value:representative_scale
                self.dynamicScale = DynamicScale(
                    possible_values=possible_values, CompareNet=CompareNet
                )
                print("Dynamic Scaled Optical Flow Enabled")

        if self.backend == "tensorrt":
            from .preflight import (
                candidate_flavors,
                format_decision,
                generation_for_capability,
                resolve_preflight,
            )
            from .trt_engine_cache import (
                KIND_RAW,
                KIND_TORCHSCRIPT,
                EngineIdentity,
                cached_engine_flavors,
                prelu_rewrite_tag,
                update_manifest,
            )
            from .trt_flavor import (
                FLAVOR_AUTO,
                FLAVORS,
                available_flavors,
                normalize_flavor,
            )
            from ..version import __version__

            precision_label = "fp16" if self.dtype == torch.float16 else "fp32"
            if self.trt_optimization_level == "auto":
                from .trt_level_adapter import resolve_level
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
                            model_arch=interpolateArch,
                            params=None,
                            width=self.pw,
                            height=self.ph,
                            precision=precision_label,
                            opt_level=5,
                        )
                resolved = resolve_level(
                    "auto", interpolateArch, None, self.width, self.height,
                    measured_build_s=measured_level_build,
                )
                log(f"TensorRT optimization level auto -> {resolved} for {interpolateArch}")
                self.trt_optimization_level = resolved
            try:
                resolved_opt_level = int(self.trt_optimization_level)
            except (TypeError, ValueError):
                resolved_opt_level = 3
            if self.trt_static_shape:
                dimensions = f"{self.width}x{self.height}"
                resolution = dimensions
                dynamic_bounds = ""
                flow_kind = KIND_RAW if os.environ.get("RVE_RAW_TRT", "0") == "1" else KIND_TORCHSCRIPT
                encode_kind = flow_kind
            else:
                for i in range(2):
                    self.trt_min_shape[i] = math.ceil(self.trt_min_shape[i] / tmp) * tmp
                    self.trt_opt_shape[i] = math.ceil(self.trt_opt_shape[i] / tmp) * tmp
                    self.trt_max_shape[i] = math.ceil(self.trt_max_shape[i] / tmp) * tmp

                dimensions = (
                    f"min-{self.trt_min_shape[0]}x{self.trt_min_shape[1]}"
                    f"_opt-{self.trt_opt_shape[0]}x{self.trt_opt_shape[1]}"
                    f"_max-{self.trt_max_shape[0]}x{self.trt_max_shape[1]}"
                )
                resolution = ""
                dynamic_bounds = dimensions
                flow_kind = KIND_TORCHSCRIPT
                encode_kind = KIND_TORCHSCRIPT

            pin_env = normalize_flavor(os.environ.get("RVE_TRT_FLAVOR", FLAVOR_AUTO))
            gpu_name = torch.cuda.get_device_name(self.device)
            try:
                capability = torch.cuda.get_device_capability(self.device)
            except Exception:
                capability = None
            generation = generation_for_capability(capability)

            def _identities_for(flavor: str, tensorrt_version: str, torch_tensorrt_version: str):
                identity_common = dict(
                    flavor=flavor,
                    tensorrt_version=tensorrt_version,
                    torch_tensorrt_version=torch_tensorrt_version,
                    model=os.path.basename(self.interpolateModel),
                    precision="fp16" if self.dtype == torch.float16 else "fp32",
                    resolution=resolution,
                    dynamic_bounds=dynamic_bounds,
                    gpu=gpu_name,
                    opt_level=self.trt_optimization_level,
                    prelu=prelu_rewrite_tag(flavor),
                    scale=self.scale,
                    ensemble=self.ensemble,
                    appendix=__version__,
                )
                flow = EngineIdentity(**identity_common, kind=flow_kind)
                encode_identity = None
                if self.encode is not None:
                    encode_identity = EngineIdentity(
                        **identity_common, kind=encode_kind, variant="encode",
                    )
                return flow, encode_identity

            # --preflight auto with both stacks installed must pick the vendor root before
            # torch_tensorrt/tensorrt is imported; the flow arch, shape, frame count and
            # cached flow/encode engines are all known here.
            from .trt_runtime_select import (
                ensure_runtime_flavor,
                profile_measured_overrides,
            )
            ensure_runtime_flavor(
                getattr(self, "preflight", "auto"),
                arch_name=interpolateArch,
                params=None,
                width=self.pw,
                height=self.ph,
                frames=getattr(self, "preflight_frames", None),
                cache_dir=os.path.dirname(self.interpolateModel),
                identity_factory=lambda flavor, trt_version, tt_version: tuple(
                    item for item in _identities_for(flavor, trt_version, tt_version)
                    if item is not None
                ),
                profile_path=getattr(self, "profile_path", None),
                precision=precision_label,
                opt_level=resolved_opt_level,
                generation=generation,
            )
            from . import tensor_rt_handler as _trt_handler_module
            from .tensor_rt_handler import TorchTensorRTHandler, load_or_rebuild

            # Cache lookup happens BEFORE the preflight estimate: a compatible cached flow
            # engine (and encode engine when present) has zero build wait.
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
            identities_by_flavor = {
                flavor: _identities_for(flavor, tensorrt_version, torch_tensorrt_version)
                for flavor in selectable
            }
            cached_identities = {}
            for flavor, (flow, encode_identity) in identities_by_flavor.items():
                cached_identities[flavor] = (
                    (flow, encode_identity) if encode_identity is not None else (flow,)
                )
            cached_flavors = cached_engine_flavors(
                os.path.dirname(self.interpolateModel), cached_identities,
            )

            # RIFE has no measured build anchors in preflight.py, so auto resolves through the
            # conservative fallback and says so in the decision log rather than ignoring preflight.
            measured_build_s, measured_ms_per_frame = profile_measured_overrides(
                getattr(self, "profile_path", None),
                flavors=selectable,
                arch_name=interpolateArch,
                params=None,
                width=self.pw,
                height=self.ph,
                precision=precision_label,
                opt_level=resolved_opt_level,
            )
            self.preflight_decision = resolve_preflight(
                getattr(self, "preflight", "auto"),
                arch_name=interpolateArch,
                params=None,
                width=self.pw,
                height=self.ph,
                frames=getattr(self, "preflight_frames", None),
                available_flavors=selectable,
                cached_flavors=cached_flavors,
                pinned_flavor=pin_env if pin_env in FLAVORS else None,
                measured_build_s=measured_build_s or None,
                measured_ms_per_frame=measured_ms_per_frame or None,
                generation=generation,
            )
            log(format_decision(self.preflight_decision))
            chosen_flavor = self.preflight_decision.flavor or selectable[0]
            trtHandler = TorchTensorRTHandler(
                model_parent_path=os.path.dirname(self.interpolateModel),
                trt_optimization_level=self.trt_optimization_level,
                preflight=self.preflight_decision.resolved,
                trt_flavor=chosen_flavor,
            )
            self.trt_handler = trtHandler
            self.trt_flavor = trtHandler.flavor
            pair = identities_by_flavor.get(trtHandler.flavor)
            if pair is None:
                pair = _identities_for(
                    trtHandler.flavor,
                    _trt_handler_module.trt.__version__,
                    _trt_handler_module.torch_tensorrt.__version__,
                )
            flow_identity, encode_identity = pair
            base_trt_engine_name = flow_identity.base_name()
            encode_trt_engine_name = base_trt_engine_name + "_encode"
            if self.encode is not None:
                encode_trt_engine_name = encode_identity.base_name()

            # lay out inputs (the same tensors are reused by the rebuild callback)
            if self.trt_static_shape:
                if self.encode:
                    flownet_inputs = (
                        torch.zeros([1, 3, self.ph, self.pw], dtype=self.dtype, device=self.device),
                        torch.zeros([1, 3, self.ph, self.pw], dtype=self.dtype, device=self.device),
                        torch.zeros([1, 1, self.ph, self.pw], dtype=self.dtype, device=self.device),
                        torch.zeros([2], dtype=torch.float, device=self.device),
                        torch.zeros([1, 2, self.ph, self.pw], dtype=torch.float, device=self.device),
                        torch.zeros([1, num_ch_for_encode, self.ph, self.pw], dtype=self.dtype, device=self.device),
                        torch.zeros([1, num_ch_for_encode, self.ph, self.pw], dtype=self.dtype, device=self.device),
                    )
                    encode_inputs = (torch.zeros([1, 3, self.ph, self.pw], dtype=self.dtype, device=self.device),)
                else:
                    flownet_inputs = (
                        torch.zeros([1, 3, self.ph, self.pw], dtype=self.dtype, device=self.device),
                        torch.zeros([1, 3, self.ph, self.pw], dtype=self.dtype, device=self.device),
                        torch.zeros([1, 1, self.ph, self.pw], dtype=self.dtype, device=self.device),
                        torch.zeros([2], dtype=torch.float, device=self.device),
                        torch.zeros([1, 2, self.ph, self.pw], dtype=torch.float, device=self.device),
                    )
                    encode_inputs = None
                flownet_dynamic_shapes = None
                encode_dynamic_shapes = None
            else:
                _min = list(reversed(self.trt_min_shape))
                _opt = list(reversed(self.trt_opt_shape))
                _max = list(reversed(self.trt_max_shape))
                if self.encode is not None:
                    flownet_inputs = (
                        torch.zeros([1, 3] + _opt, dtype=self.dtype, device=self.device),
                        torch.zeros([1, 3] + _opt, dtype=self.dtype, device=self.device),
                        torch.zeros([1, 1] + _opt, dtype=self.dtype, device=self.device),
                        torch.zeros([2], dtype=torch.float, device=self.device),
                        torch.zeros([1, 2] + _opt, dtype=torch.float, device=self.device),
                        torch.zeros([1, num_ch_for_encode] + _opt, dtype=self.dtype, device=self.device),
                        torch.zeros([1, num_ch_for_encode] + _opt, dtype=self.dtype, device=self.device),
                    )
                    encode_inputs = (torch.zeros([1, 3] + _opt, dtype=self.dtype, device=self.device),)
                else:
                    flownet_inputs = (
                        torch.zeros([1, 3] + _opt, dtype=self.dtype, device=self.device),
                        torch.zeros([1, 3] + _opt, dtype=self.dtype, device=self.device),
                        torch.zeros([1, 1] + _opt, dtype=self.dtype, device=self.device),
                        torch.zeros([2], dtype=torch.float, device=self.device),
                        torch.zeros([1, 2] + _opt, dtype=torch.float, device=self.device),
                    )
                    encode_inputs = None

                _height = torch.export.Dim("height", min=_min[0] // tmp, max=_max[0] // tmp)
                _width = torch.export.Dim("width", min=_min[1] // tmp, max=_max[1] // tmp)
                dim_height = _height * tmp
                dim_width = _width * tmp
                if self.encode is not None:
                    flownet_dynamic_shapes = {
                        "img0": {2: dim_height, 3: dim_width},
                        "img1": {2: dim_height, 3: dim_width},
                        "timestep": {2: dim_height, 3: dim_width},
                        "tenFlow_div": {},
                        "backwarp_tenGrid": {2: dim_height, 3: dim_width},
                        "f0": {2: dim_height, 3: dim_width},
                        "f1": {2: dim_height, 3: dim_width},
                    }
                    encode_dynamic_shapes = ({2: dim_height, 3: dim_width},)
                else:
                    flownet_dynamic_shapes = {
                        "img0": {2: dim_height, 3: dim_width},
                        "img1": {2: dim_height, 3: dim_width},
                        "timestep": {2: dim_height, 3: dim_width},
                        "tenFlow_div": {},
                        "backwarp_tenGrid": {2: dim_height, 3: dim_width},
                    }
                    encode_dynamic_shapes = None

            def _build_flow():
                engine = trtHandler.build_engine(
                    self.flownet, self.dtype, self.device, flownet_inputs,
                    trt_engine_name=base_trt_engine_name,
                    trt_multi_precision_engine=True,
                    dynamic_shapes=flownet_dynamic_shapes,
                    kind=flow_kind,
                )
                trtHandler.save_engine(engine, base_trt_engine_name, flownet_inputs, kind=flow_kind)
                update_manifest(os.path.dirname(self.interpolateModel), flow_identity)
                TorchUtils.clear_cache()
                return engine

            def _build_encode():
                engine = trtHandler.build_engine(
                    self.encode, self.dtype, self.device, encode_inputs,
                    trt_engine_name=encode_trt_engine_name,
                    trt_multi_precision_engine=True,
                    dynamic_shapes=encode_dynamic_shapes,
                    kind=encode_kind,
                )
                trtHandler.save_engine(engine, encode_trt_engine_name, encode_inputs, kind=encode_kind)
                if encode_identity is not None:
                    update_manifest(os.path.dirname(self.interpolateModel), encode_identity)
                TorchUtils.clear_cache()
                return engine

            if not trtHandler.check_engine_exists(base_trt_engine_name, kind=flow_kind):
                _build_flow()
            self.flownet = load_or_rebuild(
                trtHandler, base_trt_engine_name, _build_flow, kind=flow_kind,
            )

            if self.encode:
                if not trtHandler.check_engine_exists(encode_trt_engine_name, kind=encode_kind):
                    _build_encode()
                self.encode = load_or_rebuild(
                    trtHandler, encode_trt_engine_name, _build_encode, kind=encode_kind,
                )
            flow_build_s = None
            build_seconds = getattr(trtHandler, "build_seconds", None)
            if isinstance(build_seconds, dict):
                flow_build_s = build_seconds.get(base_trt_engine_name)
            if flow_build_s is None and getattr(trtHandler, "last_build_engine", None) == base_trt_engine_name:
                flow_build_s = getattr(trtHandler, "last_build_s", None)
            self._trt_profile_meta = {
                "flavor": trtHandler.flavor,
                "model_arch": interpolateArch or "",
                "params": 0,
                "width": int(self.pw),
                "height": int(self.ph),
                "precision": precision_label,
                "opt_level": resolved_opt_level,
                "build_s": flow_build_s,
            }

        self.torchUtils.sync_all_streams()

    def trt_profile_measurement(self):
        """Measured metadata for the local GPU profile (None outside the TRT path)."""
        meta = getattr(self, "_trt_profile_meta", None)
        return dict(meta) if isinstance(meta, dict) else None

    def debug_save_tensor_as_img(self, img: torch.Tensor, name: str):
        import cv2
        img = img.squeeze().permute(1,2,0).detach().cpu().numpy() * 255
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(name, img)


    @torch.inference_mode()
    def __call__(
        self,
        img1: Frame,
        transition=False,
    ) -> Generator[Frame, Frame, Frame]:  
        
        with self.torchUtils.run_stream(self.stream):  # type: ignore
            with self.torchUtils.run_stream(self.prepareStream):  # type: ignore
                if self.frame0 is None:
                    frame_tensor = img1.get_frame_tensor()
                    if frame_tensor.dtype != self.dtype:
                        frame_tensor = frame_tensor.to(self.dtype)
                    self.frame0 = F.pad(frame_tensor,self.padding)
                    if self.encode:
                        self.encode0 = self.encode_Frame(self.frame0, self.prepareStream)
                    return
            
                frame_tensor = img1.get_frame_tensor()
                if frame_tensor.dtype != self.dtype:
                    frame_tensor = frame_tensor.to(self.dtype)
                frame1 = F.pad(frame_tensor,self.padding)
            self.torchUtils.sync_stream(self.prepareStream)
            
            if self.encode:
                encode1 = self.encode_Frame(frame1, self.f2tStream)


            if self.dynamicScaledOpticalFlow:
                closest_value = self.dynamicScale.dynamicScaleCalculation(
                    self.frame0, frame1
                )
            else:
                closest_value = None

            for n in range(self.ceilInterpolateFactor - 1):
                if not transition:
                    timestep = (n + 1) * 1.0 / (self.ceilInterpolateFactor)
                    while self.flownet is None:
                        sleep(1)
                    timestep = self.timestepDict[timestep]
                    if self.backend == "pytorch":
                        if self.encode:
                            output = self.flownet(
                                self.frame0,
                                frame1,
                                timestep,
                                self.tenFlow_div,
                                self.backwarp_tenGrid,
                                self.encode0,
                                encode1,  # type: ignore
                                closest_value,
                            )
                        else:
                            output = self.flownet(
                                self.frame0,
                                frame1,
                                timestep,
                                self.tenFlow_div,
                                self.backwarp_tenGrid,
                                closest_value,
                            )
                        # self.debug_save_tensor_as_img(output, f"output/output{n}.png")
                    else:
                        if self.encode:
                            output = self.flownet(
                                self.frame0,
                                frame1,
                                timestep,
                                self.tenFlow_div,
                                self.backwarp_tenGrid,
                                self.encode0,
                                encode1,  # type: ignore
                            )
                        else:
                            output = self.flownet(
                                self.frame0,
                                frame1,
                                timestep,
                                self.tenFlow_div,
                                self.backwarp_tenGrid,
                            )
                    
                    yield img1.get_dummy_frame().set_frame_tensor(output[:, :, : self.height, : self.width])

                else:
                    yield img1


            self.torchUtils.copy_tensor(self.frame0, frame1, self.copyStream)
            if self.encode:
                self.torchUtils.copy_tensor(self.encode0, encode1, self.copyStream)  # type: ignore

            # self.debug_save_tensor_as_img(self.frame0, "frame0.png")


        self.torchUtils.sync_all_streams()

    @torch.inference_mode()
    def encode_Frame(self, frame: torch.Tensor, stream: torch.Stream):
        while self.encode is None:
            sleep(1)
        with self.torchUtils.run_stream(stream):  # type: ignore
            frame = self.encode(frame)
        self.torchUtils.sync_stream(stream)
        return frame



class InterpolateRIFEDRBA(InterpolateRifeTorch):
    
    @torch.inference_mode()
    def __call__(
        self,
        img1,
        transition=False,
    ):
        if self.frame0 is None:
            self.frame0 = img1
            out = self.drba.header(self.frame0, img1)
            yield self.tensor_to_frame(out)
        with torch.cuda.stream(self.stream):  # type: ignore
            out = self.drba.inference(img1)
            yield self.tensor_to_frame(out)