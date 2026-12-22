"""The TensorRT dual-stack catalog: pure data and command builders, no Qt/torch/network.

Two TensorRT stacks share one Python 3.12.9 environment and one CUDA PyTorch 2.15.0+cu132 install:

* ``standard`` - ``torch_tensorrt`` 2.15.0+cu132 with TensorRT 11.4.0.106 (CUDA 13 packages);
* ``rtx``      - ``torch-tensorrt-rtx`` 2.15.0 with ``tensorrt_rtx`` 1.7.1.116 (CUDA 13.4).

Each stack is installed with ``pip install --target <app_root>/vendor/<stack>`` so the two
distributions cannot overwrite each other and an uninstall removes only its own vendor root.
Uninstall never touches the shared site-packages (torch, safetensors, einops).

Wheel verification as of 2026-12-18: Linux and Windows x86_64 cp312 wheel indexes list
torch 2.15.0+cu132, torchvision 0.29.1+cu132, standard torch_tensorrt 2.15.0+cu132,
RTX torch-tensorrt-rtx 2.15.0+cu132/134, and the matching tensorrt_cu13 / tensorrt_rtx_cu13
libs and bindings; the Linux stacks were installed and exercised on the control host. Windows
wheel presence is index-verified only, not runtime-verified; macOS has no TensorRT wheels.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


STACK_STANDARD = "standard"
STACK_RTX = "rtx"
STACK_IDS: tuple[str, ...] = (STACK_STANDARD, STACK_RTX)

TORCH_VERSION = "2.15.0"
TORCH_CUDA_SUFFIX = "+cu132"
#: Verified in the isolated torch 2.15.0+cu132 probe environment (2026-12-17): the cu132 index
#: pairs torch 2.15.0 with torchvision 0.29.1+cu132.
TORCHVISION_VERSION = "0.29.1"

SHARED_TORCH_PACKAGE = f"torch=={TORCH_VERSION}{TORCH_CUDA_SUFFIX}"
SHARED_TORCH_COMMON_PACKAGES: tuple[str, ...] = ("safetensors==0.5.3", "einops==0.8.1")
#: torch_tensorrt declares dllist, psutil and filelock; with --no-deps on the vendor stacks they
#: must be installed in the shared environment or the first import fails (measured in the probes).
SHARED_TENSORRT_DEPS: tuple[str, ...] = ("dllist==2.0.0", "psutil==7.2.2", "filelock==4.6.1")

TENSORRT_VERSION = "11.4.0.106"
TENSORRT_RTX_VERSION = "1.7.1.116"

#: Packages of the pre-vendor layout: installed directly into the interpreter's site-packages instead of
#: ``<app>/vendor/trt-*``. Uninstall removes these from the shared environment too - removing only the
#: (absent) vendor roots leaves a legacy TensorRT runtime importable, so the backend keeps reporting
#: TensorRT installed after an uninstall that said it succeeded (measured 2026-12-22).
LEGACY_SITE_PACKAGES: tuple[str, ...] = (
    "torch_tensorrt",
    "torch-tensorrt-rtx",
    "tensorrt",
    "tensorrt_rtx",
    "tensorrt_cu12",
    "tensorrt_cu12_libs",
    "tensorrt_cu12_bindings",
    "tensorrt_cu13",
    "tensorrt_cu13_libs",
    "tensorrt_cu13_bindings",
    "tensorrt_rtx_cu13",
    "tensorrt_rtx_cu13_libs",
    "tensorrt_rtx_cu13_bindings",
)

PYTORCH_TEST_INDEX_URL = "https://download.pytorch.org/whl/test/"
PYTORCH_INDEX_URL = "https://download.pytorch.org/whl/"
NVIDIA_INDEX_URL = "https://pypi.nvidia.com"
TRUSTED_HOSTS: tuple[str, ...] = ("download.pytorch.org", "pypi.nvidia.com")


@dataclass(frozen=True)
class TrtStack:
    flavor: str
    display_name: str
    vendor_dirname: str
    packages: tuple[str, ...]


STACKS: dict[str, TrtStack] = {
    STACK_STANDARD: TrtStack(
        flavor=STACK_STANDARD,
        display_name="standard",
        vendor_dirname=f"trt-standard-{TORCH_VERSION}",
        packages=(
            f"torch_tensorrt=={TORCH_VERSION}{TORCH_CUDA_SUFFIX}",
            f"tensorrt=={TENSORRT_VERSION}",
            f"tensorrt_cu13=={TENSORRT_VERSION}",
            f"tensorrt-cu13_libs=={TENSORRT_VERSION}",
            f"tensorrt_cu13_bindings=={TENSORRT_VERSION}",
        ),
    ),
    STACK_RTX: TrtStack(
        flavor=STACK_RTX,
        display_name="rtx",
        vendor_dirname=f"trt-rtx-{TORCH_VERSION}",
        packages=(
            f"torch-tensorrt-rtx=={TORCH_VERSION}",
            f"tensorrt_rtx=={TENSORRT_RTX_VERSION}",
            f"tensorrt_rtx_cu13=={TENSORRT_RTX_VERSION}",
            f"tensorrt_rtx_cu13_libs=={TENSORRT_RTX_VERSION}",
            f"tensorrt_rtx_cu13_bindings=={TENSORRT_RTX_VERSION}",
        ),
    ),
}


@dataclass(frozen=True)
class StackSupport:
    """One flavor's availability for a concrete (platform, arch, python) context."""

    available: bool
    status: str  # "verified" | "conditional" | "unavailable"
    reason: str = ""
    note: str = ""


#: The single pure OS/arch/Python policy table. A missing (platform, arch, python) key is refused
#: by ``support_for`` with an explicit reason; flipping one entry is how future wheel verification
#: changes the answer.
SUPPORT_POLICY: dict[tuple[str, str, str], dict[str, StackSupport]] = {
    ("linux", "x86_64", "3.12"): {
        STACK_STANDARD: StackSupport(True, "verified"),
        STACK_RTX: StackSupport(True, "verified"),
    },
    ("win32", "x86_64", "3.12"): {
        STACK_STANDARD: StackSupport(
            True,
            "conditional",
            note="Windows x64 cp312 wheels are listed in the package indexes (torch 2.15.0+cu132, "
            "torch_tensorrt 2.15.0+cu132, tensorrt_cu13_libs and tensorrt_cu13_bindings 11.4.0.106) but Windows "
            "runtime execution is unverified; offered conditionally",
        ),
        STACK_RTX: StackSupport(
            True,
            "conditional",
            note="Windows x64 cp312 wheels are listed in the package indexes (torch 2.15.0+cu132, "
            "torch-tensorrt-rtx 2.15.0, tensorrt_rtx_cu13_libs and tensorrt_rtx_cu13_bindings 1.7.1.116) but Windows "
            "runtime execution is unverified; offered conditionally",
        ),
    },
}

#: Advisory only: the exact NVIDIA driver/CUDA minimum is UNVERIFIED in this task, so it never blocks
#: an install. Live driver verification stays on the LIVE-PROOF WANTED list.
DRIVER_ADVISORY = (
    "NVIDIA driver compatibility with the CUDA 13 TensorRT stacks is unverified by the app; "
    "update the NVIDIA driver before a live run (no blocking driver floor is enforced)"
)

_PLATFORM_ALIASES = {
    "linux": "linux",
    "win32": "win32",
    "windows": "win32",
    "darwin": "darwin",
    "macos": "darwin",
}
_ARCH_ALIASES = {
    "amd64": "x86_64",
    "x64": "x86_64",
    "x86_64": "x86_64",
    "arm64": "aarch64",
    "aarch64": "aarch64",
}


def normalize_platform(platform: str) -> str:
    text = str(platform or "").strip().lower()
    return _PLATFORM_ALIASES.get(text, text)


def normalize_arch(arch: str) -> str:
    text = str(arch or "").strip().lower()
    return _ARCH_ALIASES.get(text, text)


def normalize_python_version(python_version) -> str:
    """Return the major.minor form used by the policy table (``3.12.9``/``cp312`` -> ``3.12``)."""

    if isinstance(python_version, (tuple, list)):
        if len(python_version) >= 2:
            return f"{int(python_version[0])}.{int(python_version[1])}"
        return str(python_version)
    text = str(python_version or "").strip().lower()
    if text.startswith("cp"):
        digits = "".join(ch for ch in text[2:] if ch.isdigit())
        if len(digits) >= 2:
            return f"{digits[0]}.{digits[1:]}"
    parts = text.split(".")
    if len(parts) >= 2:
        return f"{parts[0]}.{parts[1]}"
    return text


def get_stack(flavor: str) -> TrtStack:
    try:
        return STACKS[flavor]
    except KeyError:
        raise ValueError(f"unknown TensorRT stack flavor: {flavor!r}") from None


def vendor_root(app_root: str, flavor: str) -> str:
    """The absolute vendor root for ``flavor`` under ``app_root``."""

    stack = get_stack(flavor)
    return os.path.join(app_root, "vendor", stack.vendor_dirname)


def support_for(flavor: str, platform: str, arch: str, python_version) -> StackSupport:
    """Whether ``flavor`` is installable here, with an explicit refusal reason when not."""

    get_stack(flavor)
    platform_name = normalize_platform(platform)
    arch_name = normalize_arch(arch)
    py = normalize_python_version(python_version)

    if platform_name == "darwin":
        return StackSupport(False, "unavailable", "TensorRT is not available on macOS (no TensorRT wheels for Darwin)")
    if arch_name != "x86_64":
        return StackSupport(
            False,
            "unavailable",
            f"TensorRT requires x86_64; {arch_name or 'unknown'} on {platform_name or 'unknown'} is unsupported",
        )
    if py != "3.12":
        return StackSupport(
            False,
            "unavailable",
            f"TensorRT requires CPython 3.12 (cp312 wheels); got Python {py or 'unknown'}",
        )

    entry = SUPPORT_POLICY.get((platform_name, arch_name, py))
    if entry is None:
        return StackSupport(
            False,
            "unavailable",
            f"no verified TensorRT wheels for {platform_name or 'unknown'}/{arch_name} Python {py}",
        )
    return entry[flavor]


def is_supported(flavor: str, platform: str, arch: str, python_version) -> bool:
    """Boolean shorthand for ``support_for(...).available``."""

    return support_for(flavor, platform, arch, python_version).available


def available_stacks(platform: str, arch: str, python_version) -> tuple[str, ...]:
    """Flavors that ``support_for`` allows, in stable catalog order."""

    return tuple(
        flavor
        for flavor in STACK_IDS
        if support_for(flavor, platform, arch, python_version).available
    )


def stack_refusal_message(flavor: str, platform: str, arch: str, python_version) -> str:
    """A user-facing refusal for one stack, or ``""`` when it is available."""

    stack = get_stack(flavor)
    support = support_for(flavor, platform, arch, python_version)
    if support.available:
        return ""
    return f"TensorRT {stack.display_name} stack is unavailable: {support.reason or 'unsupported platform'}"


def availability_error(platform: str, arch: str, python_version) -> str:
    """Refusal text when NO stack is available here, else ``""``."""

    if available_stacks(platform, arch, python_version):
        return ""
    reasons = []
    for flavor in STACK_IDS:
        support = support_for(flavor, platform, arch, python_version)
        if support.reason not in reasons:
            reasons.append(support.reason or "unsupported platform")
    return "TensorRT is unavailable on this system: " + "; ".join(reasons)


def driver_advisory(flavor: str) -> str:
    """Non-blocking driver note for a known flavor (never part of the support predicate)."""

    get_stack(flavor)
    return DRIVER_ADVISORY


def install_argv(flavor: str, python_executable: str, app_root: str) -> list[str]:
    """Exact ``pip install --target`` argv for one stack's vendor root (never shared torch)."""

    stack = get_stack(flavor)
    argv = [
        python_executable,
        "-m",
        "pip",
        "install",
        "--progress-bar",
        "raw",
        "--no-warn-script-location",
        "--isolated",
        "--extra-index-url",
        PYTORCH_TEST_INDEX_URL,
        "--extra-index-url",
        PYTORCH_INDEX_URL,
        "--extra-index-url",
        NVIDIA_INDEX_URL,
    ]
    for host in TRUSTED_HOSTS:
        argv += ["--trusted-host", host]
    argv += [
        "--no-deps",
        "--target",
        vendor_root(app_root, flavor),
        *stack.packages,
    ]
    return argv


_VENDOR_REMOVE_CODE = "import shutil, sys; shutil.rmtree(sys.argv[1], ignore_errors=True)"


def uninstall_argv(flavor: str, python_executable: str, app_root: str) -> list[str]:
    """Exact argv that removes ONLY ``vendor_root(app_root, flavor)`` and nothing shared."""

    root = vendor_root(app_root, flavor)
    return [python_executable, "-c", _VENDOR_REMOVE_CODE, root]
