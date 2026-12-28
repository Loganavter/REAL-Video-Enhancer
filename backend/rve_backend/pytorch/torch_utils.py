import torch
import torch.nn.functional as F
import sys
import threading

from ..utils.util import log, log_error, CudaChecker
HAS_PYTORCH_CUDA = CudaChecker().HAS_PYTORCH_CUDA

# Device/precision queries need torch only. Constructing BackendDetect probes TensorRT/torchvision/
# ncnn (~1 s on the startup path), so it is built on first use, not at torch_utils import time.
# handle_device/handle_precision deliberately use the torch-only helpers below and never touch
# BackendDetect: only an explicit backendDetect/_backend_detect request pays its runtime imports.
_backend_detect_instance = None
_backend_detect_lock = threading.Lock()


def _torch_pytorch_device():
    """Mirror of BackendDetect.__get_pytorch_device(), using the already-imported torch only."""
    version = getattr(torch, "__version__", "") or ""
    if "cu" in version:
        return "cuda"
    if "rocm" in version:
        return "rocm"
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        return "xpu"
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "CPU"


def _torch_gpu_labels():
    """Mirror of BackendDetect.get_gpus_torch() without importing torchvision/ncnn."""
    pytorch_device = _torch_pytorch_device()
    if pytorch_device == "CPU":
        return pytorch_device  # old BackendDetect quirk: returns the string, not a list
    if pytorch_device.lower() == "mps":
        return [{"index": 0, "name": "Apple MPS"}]
    torch_cmd = torch.cuda if pytorch_device in ("cuda", "rocm") else getattr(torch, "xpu")
    devices = []
    if torch_cmd.is_available():
        for dev_index in range(torch_cmd.device_count()):
            props = torch_cmd.get_device_properties(dev_index)
            devices.append(props.name)
    if not devices:
        devices.append("CPU")
    return devices


def _torch_half_precision_available():
    """Mirror of BackendDetect.get_half_precision() with torch only."""
    pytorch_device = _torch_pytorch_device()
    try:
        torch.tensor([1.0], dtype=torch.float16).to(
            device="cuda" if pytorch_device == "rocm" else pytorch_device
        )
        return True
    except Exception as e:
        log_error(str(e))
        return False


def _backend_detect():
    global _backend_detect_instance
    if _backend_detect_instance is None:
        with _backend_detect_lock:
            if _backend_detect_instance is None:
                from ..utils.backend_detect import BackendDetect
                _backend_detect_instance = BackendDetect(probe_tensorrt=False)
    return _backend_detect_instance


def __getattr__(name):
    if name == "backendDetect":
        return _backend_detect()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

import numpy as np
import os

def dummy_function(*args, **kwargs):
    """
    A dummy function that does nothing.
    This is used as a placeholder for device-specific functions that may not be available.
    """
    pass

def dummy_context_manager(*args, **kwargs):
    """
    A dummy context manager that does nothing.
    This is used as a placeholder for device-specific context managers that may not be available.
    """
    return DummyContextManager()

#: Luma coefficients for the YUV packers (`tensor_to_yuv420p10`, `tensor_to_yuv420p`).
#: Non-constant luminance, the form every SDR/HDR video pipeline actually uses.
_LUMA_MATRICES = {
    "bt709": (0.2126, 0.7152, 0.0722),
    "bt2020": (0.2627, 0.6780, 0.0593),
}


class DummyContextManager:
    def __call__ (self, *args, **kwargs):
        """
        A dummy callable that returns a DummyContextManager instance.
        This is used as a placeholder for device-specific context managers that may not be available.
        """
        return self
    def __enter__(self):
        return self  # could return any resource

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type:
            print(f"An exception occurred: {exc_type}")
        return False  # re-raise exceptions if any


class TorchUtils:
    # device and precision are in string formats, loaded straight from the command line arguments
    def __init__(self, width, height, device_type:str, hdr_mode=False, padding=None, gpu_id=0,
                 high_bitdepth: bool | None = None):
        self.width = width
        self.height = height
        self.hdr_mode = hdr_mode
        self.high_bitdepth = hdr_mode if high_bitdepth is None else high_bitdepth
        self.gpu_id = gpu_id
        if device_type == "auto":
            self.device_type = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "xpu" if torch.xpu.is_available() else "cpu"    
        else:
            self.device_type = device_type
        try:
            test_tensor = torch.tensor([1.0]).cpu().numpy()
            del test_tensor
            self.use_numpy = True
        except Exception as e:
            log(f"Failed to create a Numpy tensor, This will heavily reduce performance.")
            self.use_numpy = False
        self.__run_stream_func = self.__run_stream_function()
        self.__sync_all_streams_func = self.__sync_all_streams_function()

        # persistent pinned buffer for async GPU uploads
        self._pinned_buffer = None
        self._pinned_buffer_numel = 0
        self._pinned_buffer_dtype = None

        # rotating pool(s) of pinned host buffers for the output payload, keyed by geometry
        # (see utils.Frame.PinnedSlotPool). One pool per (slots, numel, dtype), reused for
        # every frame of a render - the reader creates a Frame per frame, the pool must not.
        self._pinned_pools: dict = {}
        self._pinned_pool_lock = threading.Lock()

    def pinned_slots(self, n: int, numel: int, dtype, allocator=None):
        """The shared pool of `n` pinned host buffers of (numel, dtype).

        `allocator(numel, dtype)` is injected so the pool can be exercised without torch;
        in the app it defaults to pinned torch memory (pageable fallback when the build
        cannot pin). See `utils.Frame.PinnedSlotPool` for the acquire/release contract.
        """
        key = (int(n), int(numel), str(dtype))
        with self._pinned_pool_lock:
            pool = self._pinned_pools.get(key)
            if pool is None:
                # imported here: utils.Frame imports this module lazily, so a module-level
                # import in either direction would be a cycle
                from ..utils.frame import PinnedSlotPool

                pool = PinnedSlotPool(n, numel, dtype, allocator=allocator)
                self._pinned_pools[key] = pool
        return pool

    def pinned_pool_stats(self) -> str:
        """One line per output pool: the numbers that show whether the writer bound us."""
        with self._pinned_pool_lock:
            pools = list(self._pinned_pools.values())
        if not pools:
            return "pinned pool: unused (no pooled output payloads)"
        return " | ".join(pool.stats() for pool in pools)

    def __sync_all_streams_function(self):
        if self.device_type == "cuda":
            return torch.cuda.synchronize
        if self.device_type == "mps":
            return torch.mps.synchronize
        if self.device_type == "cpu":
            return dummy_function  # CPU does not require explicit synchronization
        if self.device_type == "xpu":
            return torch.xpu.synchronize
        return lambda: log(f"Unknown device type {self.device_type}, skipping stream synchronization.")

    def init_stream(self, gpu_id = 0) -> torch.Stream:
        """
        Initializes the stream based on the device type.
        """
        log(f"Initializing stream for device {self.device_type} (GPU ID: {gpu_id})")
        device = self.handle_device(self.device_type, gpu_id)
        if self.device_type == "cuda":
            return torch.cuda.Stream(device=device)
        elif self.device_type == "xpu":
            return torch.xpu.Stream(device=device)
        else:
            return DummyContextManager()  # For CPU and MPS, we can use a dummy stream

    def __run_stream_function(self) -> callable:
        """
        Runs the stream based on the device type.
        """
        if self.device_type == "cuda":
            return torch.cuda.stream
        elif self.device_type == "xpu":
            return torch.xpu.stream
        else:
            return  dummy_context_manager # For CPU and MPS, we can use a dummy context manager


    def run_stream(self, stream):
        return self.__run_stream_func(stream) 

    def sync_stream(self, stream: torch.Stream):
        match self.device_type:
            case "cuda" | "xpu":
                stream.synchronize()
            case "mps":
                torch.mps.synchronize()
            case "cpu":
                pass  # CPU does not require explicit synchronization
            case _:
                log(f"Unknown device type {self.device_type}, skipping stream synchronization.")
                # For other devices, we assume no synchronization is needed.
        
    def sync_all_streams(self):
        """
        Synchronizes all streams based on the device type.
        """
        self.__sync_all_streams_func()
             
    @staticmethod
    def handle_device(device, gpu_id: int = 0) -> torch.device:
        """
        returns device based on gpu id and device parameter
        """
        log(f"Handling device: {device}, GPU ID: {gpu_id}")
        if device == "auto":
            if torch.cuda.is_available():
                torchdevice = torch.device("cuda", gpu_id)
            else:
                torchdevice = torch.device("mps" if torch.backends.mps.is_available() else "xpu" if torch.xpu.is_available() else "cpu")
        
        elif device == "cuda":
            torchdevice = torch.device(
                device, gpu_id
            )  # 0 is the device index, may have to change later
        else:
            torchdevice = torch.device(device)
    
        device_label = _torch_gpu_labels()[gpu_id]
        print("Using Device: " + str(device_label), file=sys.stderr)
        return torchdevice

    @staticmethod
    def handle_precision(precision) -> torch.dtype:
        log(f"Handling precision: {precision}")
        if precision == "auto":
            return torch.float16 if _torch_half_precision_available() else torch.float32
        if precision == "float32":
            return torch.float32
        if precision == "float16":
            return torch.float16
        if precision == "bfloat16":
            return torch.bfloat16
        return torch.float32

    @torch.inference_mode()
    def copy_tensor(self, tensorToCopy: torch.Tensor, tensorCopiedTo: torch.Tensor, stream: torch.Stream): # stream might be None
        with self.run_stream(stream):  # type: ignore
            tensorToCopy.copy_(tensorCopiedTo, non_blocking=True)
        
            self.sync_stream(stream)

    @torch.inference_mode()
    def yuv420p10_to_tensor(self, frame, stream: torch.Stream, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Packed yuv420p10le bytes -> (1,3,H,W) float on the GPU.

        Doing YUV->RGB here instead of piping rgb48le keeps the input pipe at 3 bytes/pixel
        and removes ffmpeg's own RGB conversion from the loop. BT.709, limited range,
        bilinear chroma upsampling; validated at mean |d| 1.85/255 against ffmpeg.
        """
        with self.run_stream(stream):
            raw = torch.frombuffer(frame, dtype=torch.uint16)
            n = self.width * self.height
            c = (self.height // 2) * (self.width // 2)
            planes = raw.to(device=device, non_blocking=True).half()
            y = planes[:n].view(self.height, self.width)
            uv = planes[n:n + 2 * c].view(2, self.height // 2, self.width // 2)

            y.sub_(64.0).div_(876.0)
            uv.sub_(512.0).div_(896.0)
            # both chroma planes upsampled in one call instead of two
            uv = torch.nn.functional.interpolate(uv[None], size=(self.height, self.width),
                                                 mode="bilinear", align_corners=False)[0]
            u, v = uv[0], uv[1]
            # BT.709 with green derived from (y, u, v) directly. Computing it through r and b
            # materialised two extra full frames; the algebra is the same:
            #   g = y - kr*2(1-kr)/D * v - kb*2(1-kb)/D * u,  D = 1 - kr - kb
            kr, kb = 0.2126, 0.0722
            d = 1.0 - kr - kb
            rgb = torch.empty((1, 3, self.height, self.width), dtype=torch.float16, device=device)
            torch.add(y, v, alpha=2.0 * (1.0 - kr), out=rgb[0, 0])
            torch.add(y, u, alpha=2.0 * (1.0 - kb), out=rgb[0, 2])
            torch.mul(v, -2.0 * kr * (1.0 - kr) / d, out=rgb[0, 1])
            rgb[0, 1].add_(y)
            rgb[0, 1].add_(u, alpha=-2.0 * kb * (1.0 - kb) / d)
            rgb.clamp_(0.0, 1.0)
            rgb = rgb.to(dtype=dtype)
            if stream is not None:
                self.sync_stream(stream)
        return rgb

    @torch.inference_mode()
    def frame_to_tensor(self, frame, stream: torch.Stream, device: torch.device, dtype: torch.dtype) -> torch.Tensor: # stream might be None
        with self.run_stream(stream):  # type: ignore
             # ... (tensor creation and manipulation) ...
            frame = torch.frombuffer(
                    frame,
                    dtype=torch.uint16 if self.high_bitdepth else torch.uint8,
                ).to(device=device, non_blocking=True) 
            
            frame = (
                frame
                .div(65535.0 if self.high_bitdepth else 255.0)
                .clamp(0.0, 1.0)
                .reshape(self.height, self.width, 3)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .contiguous()
                ).to(dtype=dtype, non_blocking=True)
                
            self.sync_stream(stream)

        # No explicit sync for CPU here.
        return frame
    
    @staticmethod
    def clear_cache():
        if HAS_PYTORCH_CUDA:
            torch.cuda.empty_cache()
            torch.cuda.reset_max_memory_allocated()
            torch.cuda.reset_max_memory_cached()
    
    @torch.inference_mode()
    def tensor_to_frame(self, frame: torch.Tensor, dest: torch.Tensor | None = None):
        """(1,3,H,W) float 0..1 -> HWC uint8/uint16, on the host.

        `dest` (a 1-D host buffer of `dest.numel() == H*W*3` elements, ideally pinned) is
        filled in place: one DMA and no host allocation, which is the whole point of the
        pooled output payload. Without `dest` this is exactly the previous behaviour - a
        fresh host tensor plus the numpy view of it.
        """
        # Prepare the tensor
        tensor = (
            frame.squeeze(0)
            .permute(1, 2, 0)
            .clamp(0., 1.)
            .mul(65535.0 if self.high_bitdepth else 255.0)
            .round()
            .to(torch.uint16 if self.high_bitdepth else torch.uint8)
            .contiguous()
            .detach()
        )
        if dest is not None:
            target = dest if dest.shape == tensor.shape else dest.reshape(tensor.shape)
            target.copy_(tensor, non_blocking=True)
            # the writer thread reads the host buffer next, so the DMA must have landed
            self.sync_all_streams()
            return target
        tensor = tensor.cpu()
        if self.use_numpy:
            # Convert to numpy array if possible
            return tensor.numpy()
        else:
            np_dtype = np.uint16 if self.high_bitdepth else np.uint8
            return np.array(tensor.tolist(), dtype=np_dtype)
    
    @torch.inference_mode()
    def tensor_to_yuv420p10(self, frame: torch.Tensor, pixel_format: str = "yuv420p10le",
                            dest: torch.Tensor | None = None, matrix: str = "bt709"):
        """(1,3,H,W) float 0..1 -> packed yuv420p10le bytes (limited range, `matrix` luma).

        `matrix` picks the luma coefficients: `bt709` for SDR 10-bit, `bt2020` for HDR (the encoder is told
        bt2020nc/smpte2084, so the packer must convert with the same matrix or the chroma shifts - the class of
        mistake this file has paid for twice, a P010/planar mismatch at 12.7 dB and a bt601 default at |dU| ~6.6).

        Doing this on the GPU keeps the pipe at 3 bytes/pixel instead of 6 (rgb48le) while
        preserving 10-bit precision: measured 26.6 ms vs 40.8 ms for the old uint8 rgb24
        path at 4320x7680, and vs ~80 ms for piping rgb48le. Validated against ffmpeg's
        own bt709 conversion (mean |d| 1.85/255, the remainder being chroma upsampling).

        With `dest` the packed frame is written into that 1-D uint16 host buffer instead of
        being `.tobytes()`-ed into a new one - same bytes, one less full-frame copy.
        """
        want = torch.float32 if os.environ.get("RVE_YUV10_FP32") else torch.float16
        x = frame if frame.dtype == want else frame.to(want)
        r, g, b = x[0, 0], x[0, 1], x[0, 2]
        kr, kg, kb = _LUMA_MATRICES.get(str(matrix).lower(), _LUMA_MATRICES["bt709"])
        y = (kr * r).add_(g, alpha=kg).add_(b, alpha=kb)
        cb = b.sub(y).mul_(0.5 / (1.0 - kb))
        cr = r.sub(y).mul_(0.5 / (1.0 - kr))
        # 4:2:0 chroma. `avg` averages each 2x2 block (centre siting); `left` keeps the top-left sample of the block,
        # which is the siting ffmpeg's own RGB->YUV conversion uses (MPEG-2 "left"), so a comparison against a
        # `scale=`-based render measures the conversion, not the siting. Odd sizes are padded by replication.
        if y.shape[0] % 2 or y.shape[1] % 2:
            cb = torch.nn.functional.pad(cb[None, None], (0, y.shape[1] % 2, 0, y.shape[0] % 2), mode="replicate")[0, 0]
            cr = torch.nn.functional.pad(cr[None, None], (0, y.shape[1] % 2, 0, y.shape[0] % 2), mode="replicate")[0, 0]
        chroma = str(os.environ.get("RVE_YUV10_CHROMA", "avg")).lower()
        if chroma == "left":
            # top-left sample of each 2x2 block
            cb = cb[::2, ::2]
            cr = cr[::2, ::2]
        elif chroma == "mpeg2":
            # MPEG-2 siting: the chroma sample sits at the LEFT column, between the two luma rows - the location
            # ffmpeg's own containers declare, and therefore what a decoder assumes when it upsamples.
            cb = (cb[0::2, 0::2] + cb[1::2, 0::2]) * 0.5
            cr = (cr[0::2, 0::2] + cr[1::2, 0::2]) * 0.5
        else:
            cb = torch.nn.functional.avg_pool2d(cb[None, None], 2)[0, 0]
            cr = torch.nn.functional.avg_pool2d(cr[None, None], 2)[0, 0]
        h, w = y.shape
        yq = (y.mul_(876.0).add_(64.0).round_().clamp_(64, 940)).to(torch.uint16).reshape(-1)
        uq = (cb.mul_(896.0).add_(512.0).round_().clamp_(64, 960)).to(torch.uint16).reshape(-1)
        vq = (cr.mul_(896.0).add_(512.0).round_().clamp_(64, 960)).to(torch.uint16).reshape(-1)
        if pixel_format == "p010le":
            # P010LE keeps the 10-bit sample in the MSBs of the 16-bit word (x64); with the
            # sample in the low bits ffmpeg decodes it as garbage (measured: R=B=0). CUDA has
            # no uint16 shift, so shift in int32 and come back.
            uv = torch.stack(((uq.to(torch.int32) << 6).to(torch.uint16),
                              (vq.to(torch.int32) << 6).to(torch.uint16)), dim=-1).reshape(-1)
            packed = torch.cat(((yq.to(torch.int32) << 6).to(torch.uint16), uv))
        else:
            packed = torch.cat((yq, uq, vq))
        if dest is not None:
            target = dest if dest.shape == packed.shape else dest.reshape(packed.shape)
            target.copy_(packed, non_blocking=True)
            self.sync_all_streams()  # the writer thread reads it next
            return target
        return packed.cpu().numpy()

    def tensor_to_yuv420p(self, frame, dest=None, matrix="bt709"):
        """(1,3,H,W) float 0..1 -> packed planar yuv420p bytes (limited range, `matrix` luma).

        The 8-bit counterpart of `tensor_to_yuv420p10`. Why it exists: the pipe carries `rgb24`
        = 3 bytes/pixel, while the encoder writes `yuv420p` = 1.5 - so half of every 4K frame
        crosses to the host for nothing, and ffmpeg then does RGB->YUV on the CPU with a
        `scale=` filter. Packing here halves the D2H (24.9 -> 12.4 MB at 3840x2160) and removes
        that filter: this file already carries the scars of two colour-pipe mistakes (a
        P010/planar mismatch at 12.7 dB, and a bt601 default matrix at |dU| ~6.6 levels).

        `matrix` is resolved through `utils.YuvMatrices` (`bt709` default, `bt601` for
        smpte170m/bt470bg, `bt2020` for bt2020/bt2020nc/bt2020c; an absent/unknown name falls back
        to the bt709 default, matching the 10-bit packer). The bt709 path keeps the exact previous
        arithmetic so its bytes stay bit-identical.
        """
        import torch as _t
        from ..utils.YuvMatrices import luma_coefficients, normalize_matrix

        key = normalize_matrix(matrix) or "bt709"
        kr, kg, kb = luma_coefficients(key)
        x = frame if frame.dtype == _t.float16 else frame.half()
        r, g, b = x[0, 0], x[0, 1], x[0, 2]
        y = (kr * r).add_(g, alpha=kg).add_(b, alpha=kb)
        cb = b.sub(y).mul_(0.5 / (1.0 - kb))
        cr = r.sub(y).mul_(0.5 / (1.0 - kr))
        if y.shape[0] % 2 or y.shape[1] % 2:
            pad = (0, y.shape[1] % 2, 0, y.shape[0] % 2)
            cb = _t.nn.functional.pad(cb[None, None], pad, mode="replicate")[0, 0]
            cr = _t.nn.functional.pad(cr[None, None], pad, mode="replicate")[0, 0]
        cb = _t.nn.functional.avg_pool2d(cb[None, None], 2)[0, 0]
        cr = _t.nn.functional.avg_pool2d(cr[None, None], 2)[0, 0]
        yq = (y.mul_(219.0).add_(16.0).round_().clamp_(16, 235)).to(_t.uint8).reshape(-1)
        uq = (cb.mul_(224.0).add_(128.0).round_().clamp_(16, 240)).to(_t.uint8).reshape(-1)
        vq = (cr.mul_(224.0).add_(128.0).round_().clamp_(16, 240)).to(_t.uint8).reshape(-1)
        packed = _t.cat((yq, uq, vq))
        if dest is not None:
            target = dest if dest.shape == packed.shape else dest.reshape(packed.shape)
            target.copy_(packed, non_blocking=True)
            self.sync_all_streams()  # the writer thread reads it next
            return target
        # Hand back the numpy array itself: it is freshly allocated per frame, so the writer
        # can put it straight into the pipe and we skip a full host copy of the frame
        # (18.6 MB at 2880x2160, measured ~2-3 ms/frame). bytes are only needed if a caller
        # wants an immutable snapshot.
        return packed.cpu().numpy()

    @staticmethod
    @torch.inference_mode()
    def np_to_tensor(arr: np.ndarray, device, dtype):
        import torch
        return torch.from_numpy(arr).to(device=device, dtype=dtype).permute(2, 0, 1).unsqueeze(0)

    
    @staticmethod
    @torch.inference_mode()
    def tensor_to_np(tensor: torch.Tensor) -> np.ndarray:
        return tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()

    @staticmethod
    @torch.inference_mode()
    def resize_tensor(
        tensor: torch.Tensor,
        new_width: int,
        new_height: int,
        mode: str = "bilinear",
    ) -> torch.Tensor:
        return F.interpolate(
            tensor,
            size=(new_height, new_width),
            mode=mode,
            align_corners=False if mode in ["linear", "bilinear", "bicubic", "trilinear"] else None,
        )