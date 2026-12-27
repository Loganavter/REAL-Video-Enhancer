"""The Fast preset's availability rule: the cards our int8 Triton kernels actually compile for - Ampere and up.

Re-derived 2026-12-08 from a measurement, not from the ISA: the shipped `int8_kernels.py` was AOT-compiled for every
target and the hop/tail kernels compile ONLY at sm_80+ (`mma.sync...m16n8k32...s8.s8.s32`); at sm_61/70/75 Triton's
`TritonGPUAccelerateMatmul` fails at every tile shape. PTX does have `mma.m8n8k16` s8 at sm_75 - Turing's instruction
exists and Triton never emits it - so the old `(7, 5)` floor was the ISA's answer, one generation below the toolchain's.
Report: `projects/rve/docs/notes/int8-arch-support-2026-12-08.md`. The failure is graceful (the kernels compile inside
`certify()`, the refusal is logged, the fp16 engine runs), but the gate exists so the preset is not offered at all.

Unknown capability deliberately does not hide it: on a machine where neither nvidia-smi nor the backend's torch can
answer, the probe still decides at render time, and hiding a working configuration is worse than offering one that
may fall back to float16.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

pytest.importorskip("PySide6")
pytest.importorskip("requests")

from src.system.gpu_detect import INT8_MIN_CAPABILITY, int8_decision  # noqa: E402


def test_ampere_ada_hopper_and_blackwell_are_supported():
    for capability in ((8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)):
        available, reason = int8_decision("Nvidia", capability)
        assert available, (capability, reason)


def test_turing_and_older_are_not_offered_even_though_the_isa_has_the_instruction():
    """`mma.m8n8k16` s8 exists at sm_75; Triton does not lower our dot to it (measured 2026-12-08)."""
    for capability in ((7, 5), (7, 0), (6, 1), (5, 2)):
        available, reason = int8_decision("Nvidia", capability)
        assert not available, capability
        assert "below 8.0" in reason, reason


def test_a_non_nvidia_card_has_no_cuda_path_at_all():
    available, reason = int8_decision("AMD", None)
    assert not available
    assert "AMD" in reason


def test_unknown_capability_keeps_the_option():
    available, reason = int8_decision("Nvidia", None)
    assert available
    assert "unknown" in reason


def test_the_threshold_is_the_one_the_kernels_compile_for():
    # Not "the first architecture with int8 tensor cores" (Turing) - the first one the KERNELS compile for (Ampere),
    # because Triton has no int8 dot lowering below sm_80. Measured by AOT-compiling the shipped kernels.
    assert INT8_MIN_CAPABILITY == (8, 0)


def test_fast_is_not_offered_when_triton_is_missing_from_the_backend_python(monkeypatch):
    """A capable card is not enough: the int8 kernels import Triton, and Windows torch wheels do not install it."""
    from src.system import gpu_detect as GPUDetect

    monkeypatch.setattr(GPUDetect, "compute_capability", lambda: (8, 9))
    monkeypatch.setattr(GPUDetect, "triton_available", lambda: False)

    available, reason = GPUDetect.int8_body_available()

    assert not available
    assert "Triton" in reason and "backend Python" in reason


def test_fast_is_offered_when_the_card_and_triton_are_both_present(monkeypatch):
    from src.system import gpu_detect as GPUDetect

    monkeypatch.setattr(GPUDetect, "compute_capability", lambda: (8, 9))
    monkeypatch.setattr(GPUDetect, "triton_available", lambda: True)

    available, reason = GPUDetect.int8_body_available()

    assert available
    assert "8.9" in reason


def test_triton_probe_uses_installed_runtime_roots(monkeypatch, tmp_path):
    """The UI probe must see Triton in runtimes/<channel>, like the backend --runtime-channel render."""
    import os
    from src import constants
    from src.system import gpu_detect as GPUDetect

    root = tmp_path / "runtimes" / "pytorch-cuda-cu132"
    root.mkdir(parents=True)
    (root / "runtime.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(constants, "CWD", str(tmp_path))
    seen = {}

    class _Result:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(argv, **kwargs):
        seen["argv"] = argv
        seen["env"] = kwargs.get("env")
        return _Result()

    monkeypatch.setattr(GPUDetect.subprocess, "run", fake_run)
    assert GPUDetect.triton_available() is True
    assert seen["argv"][-1] == "import triton, triton.language"
    assert seen["env"]["PYTHONPATH"].split(os.pathsep)[0] == str(root)
