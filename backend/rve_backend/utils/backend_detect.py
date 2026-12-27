
import os

from .util import log_error, suppress_stdout_stderr
from . import runtime_roots
from ..pytorch.trt_flavor import (
    FLAVORS,
    FLAVOR_AUTO,
    FLAVOR_RTX,
    FLAVOR_STANDARD,
    FlavorUnavailableError,
    active_decision,
    available_flavors,
    bootstrap_flavor,
    normalize_flavor,
    resolve_flavor,
)


def _module_paths(module):
    """Candidate filesystem paths of an imported module (package ``__path__`` too)."""

    paths = []
    filename = getattr(module, "__file__", None)
    if filename:
        paths.append(str(filename))
    package_paths = getattr(module, "__path__", None)
    if package_paths:
        try:
            paths.extend(str(item) for item in package_paths if item)
        except TypeError:
            pass
    return paths


def _within_active_roots(module, roots):
    """True when a module resolves under the activated roots (or has no path)."""

    if not roots:
        return True
    paths = _module_paths(module)
    if not paths:
        return True
    for path in paths:
        real = os.path.realpath(path)
        for root in roots:
            try:
                if os.path.commonpath([os.path.realpath(root), real]) == os.path.realpath(root):
                    return True
            except ValueError:
                continue
    return False


def _proxy_package(module):
    proxy = getattr(module, "_TensorRTProxyModule", None)
    package = getattr(proxy, "package_name", None) if proxy is not None else None
    return str(package) if package else None


def _flavor_from_package(package):
    text = str(package or "").strip().lower()
    if text in ("tensorrt_rtx", "tensorrt-rtx"):
        return FLAVOR_RTX
    if text == "tensorrt":
        return FLAVOR_STANDARD
    return None


def format_tensorrt_report_lines(
    tensorrt_version,
    flavor=None,
    torch_tensorrt_version=None,
    flavors_available=(),
) -> list[str]:
    """Additive ``--list_backends`` lines for TensorRT (no brackets, no GPU-count words).

    Keeps the existing ``TensorRT Version:`` line and the final parseable
    ``Available Backends: [...]`` line; the per-flavor tokens let DownloadTab/startup tell
    standard from RTX without breaking the legacy first-bracket list parser.
    """
    lines = [f"TensorRT Version: {tensorrt_version}"]
    selected = flavor or FLAVOR_STANDARD
    lines.append(f"TensorRT Flavor: {selected}")
    if torch_tensorrt_version:
        lines.append(f"TensorRT Torch-TensorRT Version: {torch_tensorrt_version}")
    flavors = [item for item in flavors_available if item]
    if not flavors:
        flavors = [selected]
    lines.append(f"TensorRT Flavors Available: {','.join(flavors)}")
    rtx_available = FLAVOR_RTX in flavors or selected == FLAVOR_RTX
    standard_available = FLAVOR_STANDARD in flavors or selected == FLAVOR_STANDARD
    lines.append(f"TensorRT RTX Available: {'true' if rtx_available else 'false'}")
    lines.append(
        f"TensorRT Standard Available: {'true' if standard_available else 'false'}"
    )
    return lines


class BackendDetect:
    def __init__(self, app_root=None, env=None, preflight: str = "auto", probe_tensorrt: bool = True):
        self.__torch = None
        self.__tensorrt = None
        self.__torch_tensorrt = None
        self.__ncnn = None
        self.pytorch_device = None
        self.pytorch_version = None
        self.tensorrt_flavor = None
        self.tensorrt_version = None
        self.torch_tensorrt_version = None
        self.tensorrt_runtime_package = None
        self.tensorrt_error = None
        self.app_root = app_root
        self.env = env
        self.preflight = preflight
        self._ensure_runtime_roots()
        self.tensorrt_flavors_available = available_flavors(app_root)
        try:
            import torch
            import torchvision
            self._require_active_roots("torch", torch)
            self._require_active_roots("torchvision", torchvision)
            self.__torch = torch
            self.pytorch_device = self.__get_pytorch_device()
            self.pytorch_version = self.__torch.__version__
            if probe_tensorrt:
                self._detect_tensorrt(app_root=app_root, env=env, preflight=preflight)
        except ImportError as e:
            pass
        except Exception as e:
            log_error("FATAL: " + str(e))
        try:
            from rife_ncnn_vulkan_python import Rife
            import ncnn

            self._require_active_roots("ncnn", ncnn)
            try:
                from upscale_ncnn_py import UPSCALE
            except ImportError:
                log_error(
                    "Warning: Cannot import upscale_ncnn, falling back to default ncnn processing. (Please install vcredlist on your computer to fix this!)"
                )
            self.__ncnn = ncnn
        except ImportError as e:
            pass
        except Exception as e:
            log_error("FATAL: " + str(e))

    def _ensure_runtime_roots(self):
        """Re-assert recorded manifest roots before any runtime import.

        With no active manifest channel the legacy ``sys.path`` (embedded
        site-packages and a vendor root bootstrapped by trt_flavor) is left
        untouched.  With a channel active, the recorded channel-then-stack order
        is restored idempotently so torch/torchvision/ncnn/tensorrt imports
        resolve against those roots first.
        """
        try:
            if runtime_roots.active_channel_id() is not None:
                runtime_roots.ensure_active_roots_on_path()
        except Exception:
            pass

    def _require_active_roots(self, name, module):
        roots = runtime_roots.active_roots()
        if not roots:
            return
        if not _within_active_roots(module, roots):
            paths = _module_paths(module)
            raise ImportError(
                f"{name} resolved outside the activated runtime roots {roots!r}: {paths!r}"
            )

    def _record_tensorrt(self, tensorrt_module, torch_tensorrt_module, decision_flavor):
        self._require_active_roots("tensorrt", tensorrt_module)
        self._require_active_roots("torch_tensorrt", torch_tensorrt_module)
        proxy_package = _proxy_package(torch_tensorrt_module)
        actual = _flavor_from_package(proxy_package)
        self.__tensorrt = tensorrt_module
        self.__torch_tensorrt = torch_tensorrt_module
        self.tensorrt_version = getattr(tensorrt_module, "__version__", None)
        self.torch_tensorrt_version = getattr(torch_tensorrt_module, "__version__", None)
        self.tensorrt_flavor = actual or decision_flavor
        self.tensorrt_runtime_package = proxy_package or (
            "tensorrt_rtx" if self.tensorrt_flavor == FLAVOR_RTX else "tensorrt"
        )

    def _import_runtime(self):
        # torch_tensorrt FIRST: under RTX it installs the `tensorrt` alias; reversing the
        # order hides the RTX stack on an RTX-only install.
        with suppress_stdout_stderr():
            import torch_tensorrt
            import tensorrt
        return tensorrt, torch_tensorrt

    def _detect_tensorrt(self, app_root=None, env=None, preflight="auto"):
        raw_env = env if env is not None else __import__("os").environ
        pin = normalize_flavor(raw_env.get("RVE_TRT_FLAVOR", FLAVOR_AUTO))
        try:
            active = active_decision()
            if (
                active is not None
                and app_root is None
                and env is None
                and normalize_flavor(preflight) == FLAVOR_AUTO
                and pin == FLAVOR_AUTO
            ):
                # torch_utils only constructs BackendDetect when backendDetect/_backend_detect is
                # explicitly requested (not for handle_device/handle_precision). Re-resolving
                # auto there would replace the process flavor the backend bootstrapped
                # from --preflight fast/best before any runtime import.
                decision = active
            else:
                decision = resolve_flavor(preflight=preflight, app_root=app_root, env=env)
                bootstrap_flavor(decision, app_root=app_root)
        except FlavorUnavailableError as exc:
            self.tensorrt_error = str(exc)
            if pin in FLAVORS:
                log_error(str(exc))
                return
            # No vendor roots resolved (CPU machine / legacy dev checkout). Try the already
            # installed runtime so old setups still report TensorRT; stay quiet when absent.
            try:
                tensorrt, torch_tensorrt = self._import_runtime()
            except ImportError:
                return
            except Exception as error:
                log_error("FATAL: " + str(error))
                return
            try:
                self._record_tensorrt(tensorrt, torch_tensorrt, FLAVOR_STANDARD)
            except ImportError as error:
                self.tensorrt_error = str(error)
                return
            return
        try:
            tensorrt, torch_tensorrt = self._import_runtime()
        except ImportError:
            self.tensorrt_error = "torch_tensorrt/tensorrt is not importable from the selected vendor root"
            return
        except Exception as error:
            self.tensorrt_error = str(error)
            log_error("FATAL: " + str(error))
            return
        try:
            self._record_tensorrt(tensorrt, torch_tensorrt, decision.resolved)
        except ImportError as error:
            self.tensorrt_error = str(error)
            return

    def __get_pytorch_device(self):
        if "cu" in self.__torch.__version__: return "cuda" 
        if "rocm" in self.__torch.__version__: return "rocm"
        if self.__torch.xpu.is_available(): return "xpu"
        if self.__torch.backends.mps.is_available(): return "mps"
        return "CPU"

    def get_tensorrt(self):
        if self.__tensorrt: return self.__tensorrt.__version__

    def get_tensorrt_flavor(self):
        """``standard`` or ``rtx`` when TensorRT is importable, else None."""
        return self.tensorrt_flavor

    def get_torch_tensorrt(self):
        if self.__torch_tensorrt:
            return getattr(self.__torch_tensorrt, "__version__", self.torch_tensorrt_version)
        return self.torch_tensorrt_version

    def get_tensorrt_runtime_package(self):
        return self.tensorrt_runtime_package

    def get_available_tensorrt_flavors(self):
        return tuple(self.tensorrt_flavors_available)
    
    def get_ncnn(self):
        if self.__ncnn: return self.__ncnn.__version__

    def get_half_precision(self):
        """
        Function that checks if the torch backend supports bfloat16
        """

        try:
            x = self.__torch.tensor([1.0], dtype=self.__torch.float16).to(device="cuda" if self.pytorch_device == "rocm" else self.pytorch_device)
            return True
        except Exception as e:
            log_error(str(e))
            return False    
    
    def get_gpus_torch(self):
        """
        Function that returns a list of available GPU names using PyTorch.
        """
        
        devices = []
        
        if self.__torch:
            if self.pytorch_device == "CPU": return self.pytorch_device
            if self.pytorch_device.lower() == "mps": return [{"index": 0, "name": "Apple MPS"}]
            torch_cmd_dict = {
            "cuda": self.__torch.cuda,
            "xpu": self.__torch.xpu,
            "rocm": self.__torch.cuda,  
            }

            torch_cmd = torch_cmd_dict[self.pytorch_device]
            if torch_cmd.is_available():
                for dev_index in range(torch_cmd.device_count()):
                    props = torch_cmd.get_device_properties(dev_index)
                    devices.append(props.name)
            if not devices:
                devices.append("CPU")
       
        return devices

    def get_gpus_ncnn(self):
        if self.__ncnn:
            from ..constants import PLATFORM
            if PLATFORM == "win32":
                # this is to prevent ncnn from creating a crashdump file on windows, despite working.
                # Dont know the side effects of this, but if there are thats for a later me to figure out.
                try:
                    import ctypes
                    SEM_NOGPFAULTERRORBOX = 0x0002
                    SEM_FAILCRITICALERRORS = 0x0001

                    ctypes.windll.kernel32.SetErrorMode(
                        SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX
                    )
                except Exception as e:
                    log_error(str(e))
            devices = []
            try:
                with suppress_stdout_stderr():

                    gpu_count = self.__ncnn.get_gpu_count()
                    if gpu_count < 1:
                        return ["CPU"]
                    for i in range(gpu_count):
                        device = self.__ncnn.get_gpu_device(i)
                        gpu_info = device.info()
                        devices.append(gpu_info.device_name())
                return devices
            except Exception:
                return ["CPU"]
            except Exception as e:
                log_error(str(e))
                return "Unable to get NCNN GPU"