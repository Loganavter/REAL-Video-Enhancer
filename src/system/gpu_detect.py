try:
    from ..constants import PLATFORM
    from ..Util import log
except Exception:
    PLATFORM = 'win32'
    def log(msg): print(msg)
import os
import subprocess
import re

class GPUDetect:
    def __init__(self):
        self.gpu_info = self.get_gpu_info()

    def get_gpu_info(self):
        if PLATFORM == "win32":
            try:
                output = subprocess.check_output(
                    "nvidia-smi", shell=True
                ).decode()
                return str(output.strip().split("\n"))
            except Exception:
                return "Unable to retrieve GPU info on Windows"

        elif PLATFORM == "darwin":  # macOS
            try:
                output = subprocess.check_output(
                    "system_profiler SPDisplaysDataType | grep Vendor", shell=True
                ).decode()
                return output.strip().split(":")[1].strip()
            except Exception:
                return "Unable to retrieve GPU info on macOS"

        elif PLATFORM == "linux":
            try:
                # Try lspci command first
                output = subprocess.check_output("lspci | grep -i vga", shell=True).decode()
                return output.strip().split(":")[2].strip()
            except Exception:
                try:
                    # If lspci fails, try reading from /sys/class/graphics
                    with open("/sys/class/graphics/fb0/device/vendor", "r") as f:
                        vendor_id = f.read().strip()
                    return f"Vendor ID: {vendor_id}"
                except Exception:
                    return "Unable to retrieve GPU info on Linux"

        else:
            return "Unsupported operating system"


    def getVendor(self):
        """
        Gets GPU vendor of the system
        vendors = ["Intel", "AMD", "Nvidia"]
        """
        vendors = ["Intel", "AMD", "Nvidia"]
        for vendor in vendors:
            print(self.gpu_info)
            if vendor.lower() in self.gpu_info.lower():
                return vendor
        return None

    def getModelOfGPU(self):
        vendor = self.getVendor()
        model = "0"
        if vendor == "Nvidia":
            try:
                model = re.findall(r"RTX \d\d\d\d", self.gpu_info)[0]
                log("GPU Model Found: " + vendor + " " + model)
            except Exception:
                log("Couldnt find gpu model, " + self.gpu_info)
        return model

    def getPyTorchFeatures(self) -> str | None:
        try:
            if int(self.getModelOfGPU()[4]) >= 2 and self.getVendor() == "Nvidia":
                return "cuda"
        except Exception:
            return None
        return None

if __name__ == '__main__':
    print(GPUDetect().getPyTorchFeatures())


# --- what the int8 body needs from the card --------------------------------------------------------------
#
# The Fast preset swaps the model's body for Triton kernels that accumulate in int32 (`backend/rve_backend/pytorch/
# compact/int8_kernels.py`, `tl.dot(..., out_dtype=tl.int32)`). `tl.dot` with int8 lowers to the integer tensor-core
# instruction, which exists from Turing (compute capability 7.5) onward; below that Triton has nothing to lower to,
# so the body is not a slower path there - it is an unavailable one.
#
# Unknown capability does NOT hide the option: on a machine where neither nvidia-smi nor the backend's torch can
# answer, the probe still decides at render time, and hiding a working configuration is worse than offering one
# that may fall back to fp16.

#: Ampere, not Turing. Measured 2026-12-08 by AOT-compiling the shipped `int8_kernels.py` with Triton for each target:
#: the hop and tail kernels compile ONLY at sm_80+ (`mma.sync...m16n8k32...s8.s8.s32`; sm_90 emits
#: `wgmma.mma_async.m64n64k32`), and at sm_61/70/75 Triton's `TritonGPUAccelerateMatmul` fails at EVERY tile shape,
#: including a hand-written 16x8x32. PTX itself has `mma.m8n8k16` s8 at sm_75 - Turing's instruction exists, Triton
#: never emits it - so the floor is the TOOLCHAIN's, not the ISA's. Report:
#: `projects/rve/docs/notes/int8-arch-support-2026-12-08.md`. The failure is graceful either way (the kernels compile
#: inside `certify()`, the refusal is logged and the fp16 engine runs), but offering a preset whose first frame cannot
#: compile is the one thing the gate exists to prevent.
INT8_MIN_CAPABILITY = (8, 0)


_DRM_VENDOR_NAMES = {"0x8086": "intel", "0x1002": "amd", "0x10de": "nvidia"}


def render_node_vendors() -> set[str]:
    """GPU vendors behind DRM render nodes (`/sys/class/drm/renderD*`), as names.

    Linux-only evidence (empty elsewhere): a node exists exactly when a
    kernel driver exposes hardware acceleration - VAAPI applicability reads
    the set's non-emptiness, QSV the Intel entry, AMF the AMD one. An unknown
    vendor id keeps its hex form, so a future GPU still counts as a node.
    """
    vendors: set[str] = set()
    try:
        import glob

        for path in glob.glob("/sys/class/drm/renderD*/device/vendor"):
            try:
                with open(path, "r") as handle:
                    raw = handle.read().strip().lower()
            except OSError:
                continue
            if raw:
                vendors.add(_DRM_VENDOR_NAMES.get(raw, raw))
    except Exception:
        pass
    return vendors


def _parse_vendor_names(text) -> set[str]:
    """Vendor names found in adapter descriptions: `{'nvidia', 'intel', 'amd'}`.

    `Win32_VideoController` / registry `DriverDesc` / `lspci` / `system_profiler` all name the
    adapter in prose; this is the one place that turns those names into the vendor tokens the
    encoder catalog understands. "Radeon" and "Advanced Micro Devices" are AMD spellings.
    """
    low = str(text or "").lower()
    vendors: set[str] = set()
    if "nvidia" in low:
        vendors.add("nvidia")
    if "intel" in low:
        vendors.add("intel")
    if "amd" in low or "radeon" in low or "advanced micro devices" in low:
        vendors.add("amd")
    return vendors


def _windows_registry_gpu_names() -> list[str]:
    """Display-adapter descriptions from the Windows display class registry key, or `[]`.

    Reads `DriverDesc` for every numeric adapter subkey under the display class GUID. No child
    process and no `wmic` (removed in Windows 11 24H2+): the same no-shell rule `getCPUInfo`
    follows for the CPU name.
    """
    try:
        import winreg

        base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        names: list[str] = []
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as root:
            index = 0
            while True:
                try:
                    subkey = winreg.EnumKey(root, index)
                except OSError:
                    break
                index += 1
                if not str(subkey).isdigit():
                    continue
                try:
                    with winreg.OpenKey(root, subkey) as key:
                        desc, _kind = winreg.QueryValueEx(key, "DriverDesc")
                    if str(desc).strip():
                        names.append(str(desc))
                except OSError:
                    continue
        return names
    except Exception:
        return []


def host_gpu_vendors() -> set[str]:
    """GPU vendors actually present on this host, as `{'nvidia', 'intel', 'amd'}`.

    Linux reads the DRM render-node vendor ids (with an `lspci` fallback when no node is
    visible); Windows reads the display-class registry adapter descriptions with an
    `nvidia-smi` fallback (so a hybrid NVIDIA + basic-display machine still reports NVIDIA);
    macOS reads `system_profiler`. Empty means the probe could not name a vendor - the
    encoder catalog then offers software codecs only, never another vendor's hardware stack.
    """
    if PLATFORM == "linux":
        vendors = render_node_vendors()
        if vendors:
            return vendors
        try:
            output = subprocess.check_output(
                ["lspci"], text=True, timeout=5, stderr=subprocess.DEVNULL)
            return _parse_vendor_names(output)
        except Exception:
            return set()
    if PLATFORM == "win32":
        vendors = _parse_vendor_names(" ".join(_windows_registry_gpu_names()))
        if not vendors:
            try:
                output = subprocess.check_output(
                    ["powershell", "-NoProfile", "-NonInteractive", "-Command",
                     "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"],
                    text=True, timeout=10, stderr=subprocess.DEVNULL)
                vendors = _parse_vendor_names(output)
            except Exception:
                vendors = set()
        if "nvidia" not in vendors:
            try:
                output = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                    text=True, timeout=5, stderr=subprocess.DEVNULL)
                vendors |= _parse_vendor_names(output)
            except Exception:
                pass
        return vendors
    if PLATFORM == "darwin":
        try:
            output = subprocess.check_output(
                ["system_profiler", "SPDisplaysDataType"], text=True, timeout=10,
                stderr=subprocess.DEVNULL)
            return _parse_vendor_names(output)
        except Exception:
            return set()
    return set()


def _runtime_probe_env():
    """Environment for probes run by the legacy Python executable.

    The backend render receives ``--runtime-channel`` and activates the manifest runtime
    root itself, so torch/triton live under ``runtimes/<channel>/`` rather than in the
    embedded interpreter's site-packages. Probes started by the UI have no such flag; put
    every installed runtime root (a directory with ``runtime.json``) on PYTHONPATH so the
    availability check sees the same packages the backend will import at render time.
    """
    env = os.environ.copy()
    try:
        from .. import constants
        root = getattr(constants, "CWD", None) or os.getcwd()
    except Exception:
        root = os.getcwd()
    roots = []
    runtimes = os.path.join(str(root), "runtimes")
    try:
        for name in sorted(os.listdir(runtimes)):
            path = os.path.join(runtimes, name)
            if os.path.islink(path) or not os.path.isdir(path):
                continue
            if os.path.isfile(os.path.join(path, "runtime.json")):
                roots.append(path)
    except OSError:
        pass
    if roots:
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = os.pathsep.join(roots + ([existing] if existing else []))
    return env


def compute_capability():
    """(major, minor) of the first CUDA GPU, or None when it cannot be determined without a full torch import."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True, timeout=5, stderr=subprocess.DEVNULL,
        )
        major, minor = out.strip().splitlines()[0].strip().split(".")
        return int(major), int(minor)
    except Exception:
        pass
    try:
        from ..constants import PYTHON_EXECUTABLE_PATH
        result = subprocess.run(
            [PYTHON_EXECUTABLE_PATH, "-c", "import torch;print(*torch.cuda.get_device_capability(0))"],
            capture_output=True, text=True, timeout=40, env=_runtime_probe_env(),
        )
        if result.returncode == 0 and result.stdout.strip():
            major, minor = result.stdout.split()[:2]
            return int(major), int(minor)
    except Exception:
        pass
    return None


def int8_decision(vendor, capability):
    """Pure decision, so it can be tested without a GPU: (available, reason)."""
    if vendor is not None and vendor != "Nvidia":
        return False, f"{vendor} GPU: the int8 body is a CUDA/Triton kernel path"
    if capability is None:
        return True, "compute capability unknown; the probe decides at render time"
    if tuple(capability) < INT8_MIN_CAPABILITY:
        return False, (f"compute capability {capability[0]}.{capability[1]} is below "
                       f"{INT8_MIN_CAPABILITY[0]}.{INT8_MIN_CAPABILITY[1]}: no int8 tensor cores")
    return True, f"compute capability {capability[0]}.{capability[1]}"


def triton_available():
    """Whether the backend Python can import Triton (the Fast preset's int8 kernels require it).

    PyTorch's Linux wheels pull Triton in; its Windows wheels do not (Windows builds are the separate
    `triton-windows` distribution, added to DownloadDeps). When it is missing the kernels import fails
    with `No module named 'triton'` and the render silently falls back to the fp16 engine, so the
    preset must not be advertised as available just because the GPU can run it.
    """
    try:
        from ..constants import PYTHON_EXECUTABLE_PATH
        result = subprocess.run(
            [PYTHON_EXECUTABLE_PATH, "-c", "import triton, triton.language"],
            capture_output=True, text=True, timeout=40, env=_runtime_probe_env(),
        )
        return result.returncode == 0
    except Exception:
        return False


def int8_body_available():
    """Whether the Fast preset can run here: (available, human-readable reason)."""
    capability = compute_capability()
    vendor = "Nvidia" if capability is not None else GPUDetect().getVendor()
    available, reason = int8_decision(vendor, capability)
    if available and not triton_available():
        return False, ("Triton is not installed in the backend Python (install the PyTorch/CUDA "
                       "dependencies on the Download page)")
    return available, reason

