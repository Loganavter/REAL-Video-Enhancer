"""Pure catalog tests for the TensorRT dual-stack installer (no Qt, torch, network or GPU)."""

from __future__ import annotations

import os

import pytest

from src.integrations import TrtStacks
from src.models.BuiltInTorchVersions import Torch2_15, TorchVersion


STANDARD_PACKAGES = (
    "torch_tensorrt==2.15.0+cu132",
    "tensorrt==11.4.0.106",
    "tensorrt_cu13==11.4.0.106",
    "tensorrt-cu13_libs==11.4.0.106",
    "tensorrt_cu13_bindings==11.4.0.106",
)
RTX_PACKAGES = (
    "torch-tensorrt-rtx==2.15.0",
    "tensorrt_rtx==1.7.1.116",
    "tensorrt_rtx_cu13==1.7.1.116",
    "tensorrt_rtx_cu13_libs==1.7.1.116",
    "tensorrt_rtx_cu13_bindings==1.7.1.116",
)


def _expected_install_argv(python, root, packages):
    return [
        python,
        "-m",
        "pip",
        "install",
        "--progress-bar",
        "raw",
        "--no-warn-script-location",
        "--isolated",
        "--extra-index-url",
        "https://download.pytorch.org/whl/test/",
        "--extra-index-url",
        "https://download.pytorch.org/whl/",
        "--extra-index-url",
        "https://pypi.nvidia.com",
        "--trusted-host",
        "download.pytorch.org",
        "--trusted-host",
        "pypi.nvidia.com",
        "--no-deps",
        "--target",
        root,
        *packages,
    ]


def test_stack_ids_and_flavors_are_frozen():
    assert TrtStacks.STACK_IDS == ("standard", "rtx")
    assert TrtStacks.STACK_STANDARD == "standard"
    assert TrtStacks.STACK_RTX == "rtx"
    assert set(TrtStacks.STACKS) == {"standard", "rtx"}


def test_vendor_roots_are_exact_paths_under_the_app_root():
    # Expected paths go through os.path.join: on Windows the production path builder joins with "\\"
    # (a literal "/opt/rve/vendor/..." expectation was a POSIX-only test and failed on the Windows host).
    assert TrtStacks.vendor_root("/opt/rve", "standard") == os.path.join("/opt/rve", "vendor", "trt-standard-2.15.0")
    assert TrtStacks.vendor_root("/opt/rve", "rtx") == os.path.join("/opt/rve", "vendor", "trt-rtx-2.15.0")
    assert TrtStacks.vendor_root("/srv/app", "standard") == os.path.join("/srv/app", "vendor", "trt-standard-2.15.0")
    assert TrtStacks.vendor_root("/srv/app", "standard") != TrtStacks.vendor_root("/srv/app", "rtx")
    with pytest.raises(ValueError):
        TrtStacks.vendor_root("/srv/app", "nope")


def test_package_pins_match_the_verified_dual_stack_catalog():
    assert TrtStacks.TORCH_VERSION == "2.15.0"
    assert TrtStacks.TORCH_CUDA_SUFFIX == "+cu132"
    assert TrtStacks.TORCHVISION_VERSION == "0.29.1"
    assert TrtStacks.TORCHVISION_VERSION  # explicit
    assert TrtStacks.SHARED_TORCH_PACKAGE == "torch==2.15.0+cu132"
    assert TrtStacks.STACKS["standard"].packages == STANDARD_PACKAGES
    assert TrtStacks.STACKS["rtx"].packages == RTX_PACKAGES
    for flavor in TrtStacks.STACK_IDS:
        packages = TrtStacks.STACKS[flavor].packages
        assert not any("10.12" in p or "cu12" in p for p in packages)
        assert not any(p.startswith("torch==") for p in packages), "stacks must not pin/replace shared torch"


def test_linux_x86_64_python312_allows_both_stacks():
    for flavor in ("standard", "rtx"):
        support = TrtStacks.support_for(flavor, "linux", "x86_64", "3.12.9")
        assert support.available is True
        assert support.status == "verified"
        assert support.reason == ""
        assert TrtStacks.is_supported(flavor, "linux", "x86_64", "3.12.9") is True
    assert TrtStacks.available_stacks("linux", "x86_64", "3.12.9") == ("standard", "rtx")
    assert TrtStacks.available_stacks("linux", "x86_64", "3.12") == ("standard", "rtx")
    assert TrtStacks.available_stacks("linux", "x86_64", (3, 12)) == ("standard", "rtx")


def test_windows_x64_both_stacks_are_conditional_with_index_verified_wheels():
    standard = TrtStacks.support_for("standard", "win32", "x86_64", "3.12.9")
    assert standard.available is True
    assert standard.status == "conditional"
    assert "unverified" in standard.note
    assert "torch_tensorrt" in standard.note and "tensorrt_cu13_bindings" in standard.note
    assert "torch 2.15.0+cu132" in standard.note

    rtx = TrtStacks.support_for("rtx", "win32", "x86_64", "3.12.9")
    assert rtx.available is True
    assert rtx.status == "conditional"
    assert "unverified" in rtx.note
    assert "torch 2.15.0+cu132" in rtx.note
    assert "tensorrt_rtx_cu13_bindings" in rtx.note

    assert TrtStacks.available_stacks("win32", "x86_64", "3.12.9") == ("standard", "rtx")
    assert TrtStacks.stack_refusal_message("standard", "win32", "x86_64", "3.12.9") == ""
    assert TrtStacks.stack_refusal_message("rtx", "win32", "x86_64", "3.12.9") == ""
    # AMD64 / windows aliases normalize to the same policy row.
    assert TrtStacks.available_stacks("windows", "AMD64", "3.12.9") == ("standard", "rtx")


def test_macos_is_refused_for_both_stacks_with_an_explicit_reason():
    for arch in ("x86_64", "arm64", "aarch64"):
        for flavor in ("standard", "rtx"):
            support = TrtStacks.support_for(flavor, "darwin", arch, "3.12.9")
            assert support.available is False
            assert "macOS" in support.reason
            assert "TensorRT" in support.reason
    assert TrtStacks.available_stacks("darwin", "arm64", "3.12.9") == ()
    error = TrtStacks.availability_error("darwin", "arm64", "3.12.9")
    assert "macOS" in error and "TensorRT is unavailable" in error


def test_non_x86_64_arches_are_refused_with_reason():
    for arch in ("aarch64", "arm64", "riscv64"):
        for flavor in ("standard", "rtx"):
            support = TrtStacks.support_for(flavor, "linux", arch, "3.12.9")
            assert support.available is False
            assert "x86_64" in support.reason
            assert arch.replace("arm64", "aarch64") in support.reason
    assert TrtStacks.available_stacks("linux", "aarch64", "3.12.9") == ()
    assert "x86_64" in TrtStacks.availability_error("linux", "aarch64", "3.12.9")


def test_non_cp312_python_is_refused_with_reason():
    for python in ("3.11.9", "3.13.0", "3.14.10", "3.10"):
        for flavor in ("standard", "rtx"):
            support = TrtStacks.support_for(flavor, "linux", "x86_64", python)
            assert support.available is False
            assert "CPython 3.12" in support.reason
            assert "cp312" in support.reason
            assert "3.12" in support.reason
    assert TrtStacks.available_stacks("linux", "x86_64", "3.13.0") == ()
    assert TrtStacks.available_stacks("linux", "x86_64", "cp312") == ("standard", "rtx")
    assert TrtStacks.available_stacks("linux", "x86_64", "cp311") == ()


def test_unknown_platform_fails_closed_with_explicit_reason():
    support = TrtStacks.support_for("standard", "freebsd", "x86_64", "3.12.9")
    assert support.available is False
    assert support.status == "unavailable"
    assert "freebsd" in support.reason
    assert "no verified TensorRT wheels" in support.reason


def test_install_argv_per_stack_is_exact_and_isolated():
    standard = TrtStacks.install_argv("standard", "/app/python/bin/python3", "/opt/rve")
    assert standard == _expected_install_argv(
        "/app/python/bin/python3",
        os.path.join("/opt/rve", "vendor", "trt-standard-2.15.0"),
        STANDARD_PACKAGES,
    )
    rtx = TrtStacks.install_argv("rtx", "/app/python/bin/python3", "/opt/rve")
    assert rtx == _expected_install_argv(
        "/app/python/bin/python3",
        os.path.join("/opt/rve", "vendor", "trt-rtx-2.15.0"),
        RTX_PACKAGES,
    )
    for argv, forbidden_package in ((standard, "torch-tensorrt-rtx"), (rtx, "torch_tensorrt")):
        assert "--target" in argv
        assert argv[argv.index("--target") + 1].startswith(os.path.join("/opt/rve", "vendor") + os.sep)
        assert "--no-deps" in argv
        assert "https://pypi.nvidia.com" in argv
        assert "--isolated" in argv
        assert not any(forbidden_package in item for item in argv)
        assert not any(item == "torch" or item.startswith("torch==") for item in argv)
    assert TrtStacks.install_argv("standard", "/py", "/app")[-len(STANDARD_PACKAGES):] == list(STANDARD_PACKAGES)


def test_uninstall_argv_removes_only_its_own_vendor_root():
    standard = TrtStacks.uninstall_argv("standard", "/py", "/opt/rve")
    rtx = TrtStacks.uninstall_argv("rtx", "/py", "/opt/rve")
    assert standard[0] == "/py" and standard[1] == "-c"
    assert standard[-1] == os.path.join("/opt/rve", "vendor", "trt-standard-2.15.0")
    assert rtx[-1] == os.path.join("/opt/rve", "vendor", "trt-rtx-2.15.0")
    assert standard[-1] != rtx[-1]
    for argv, other_root in ((standard, rtx[-1]), (rtx, standard[-1])):
        assert "rmtree" in argv[2]
        assert other_root not in argv
        assert not any(token in " ".join(argv) for token in ("safetensors", "einops", "tensorrt==", "torch=="))
        assert "pip" not in argv
        assert "uninstall" not in argv


def test_driver_compatibility_is_advisory_and_never_blocks_supported_stacks():
    advisory = TrtStacks.driver_advisory("standard")
    assert "unverified" in advisory
    assert "driver" in advisory.lower()
    # The advisory is not a support predicate: Linux x64 cp312 remains available despite it.
    assert TrtStacks.available_stacks("linux", "x86_64", "3.12.9") == ("standard", "rtx")
    with pytest.raises(ValueError):
        TrtStacks.driver_advisory("nope")


def test_torch_2_15_is_built_in_with_the_verified_cuda_stack():
    assert Torch2_15 in TorchVersion.__subclasses__()
    assert Torch2_15.torch_version == TrtStacks.TORCH_VERSION
    assert Torch2_15.cuda_version == TrtStacks.TORCH_CUDA_SUFFIX
    assert Torch2_15.torchvision_version == TrtStacks.TORCHVISION_VERSION
