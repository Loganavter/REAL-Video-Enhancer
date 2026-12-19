try:
    from ...constants import PLATFORM
    from ...Util import log
except Exception:
    PLATFORM = 'win32'
    def log(msg): print(msg)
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
# The Fast preset swaps the model's body for Triton kernels that accumulate in int32 (`backend/src/pytorch/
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
        from ...constants import PYTHON_EXECUTABLE_PATH
        result = subprocess.run(
            [PYTHON_EXECUTABLE_PATH, "-c", "import torch;print(*torch.cuda.get_device_capability(0))"],
            capture_output=True, text=True, timeout=40,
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
        from ...constants import PYTHON_EXECUTABLE_PATH
        result = subprocess.run(
            [PYTHON_EXECUTABLE_PATH, "-c", "import triton, triton.language"],
            capture_output=True, text=True, timeout=40,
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

