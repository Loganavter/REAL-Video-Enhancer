"""Auto flavor selection before runtime import: cache-aware, pure-stdlib tests.

No torch / torch_tensorrt / tensorrt / GPU is imported or launched here; the helper and
engine-identity modules are pure stdlib and operate on temporary vendor roots.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

tf = importlib.import_module("backend.src.pytorch.trt_flavor")
select = importlib.import_module("backend.src.pytorch.trt_runtime_select")
cache = importlib.import_module("backend.src.pytorch.trt_engine_cache")


@pytest.fixture(autouse=True)
def _restore_flavor():
    original_path = list(sys.path)
    tf.set_active_decision(None)
    try:
        yield
    finally:
        sys.path[:] = original_path
        tf.set_active_decision(None)


def _make_root(tmp_path: Path, *flavors: str) -> Path:
    for flavor in flavors:
        (tmp_path / "vendor" / tf.VENDOR_DIR_NAMES[flavor]).mkdir(parents=True, exist_ok=True)
    return tmp_path


def _metadata(app_root: Path, flavor: str, *, trt: str, tt: str) -> None:
    root = Path(tf.vendor_root(flavor, app_root))
    if flavor == "standard":
        dists = (("tensorrt", trt), ("torch_tensorrt", tt))
    else:
        dists = (("tensorrt_rtx", trt), ("torch-tensorrt-rtx", tt))
    for name, version in dists:
        info = root / f"{name.replace('-', '_')}-{version}.dist-info"
        info.mkdir(parents=True, exist_ok=True)
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
            encoding="utf-8",
        )


def _identity(flavor: str, trt: str, tt: str) -> cache.EngineIdentity:
    return cache.EngineIdentity(
        flavor=flavor,
        tensorrt_version=trt,
        torch_tensorrt_version=tt,
        model="m.pth",
        precision="fp16",
        resolution="854x480",
        gpu="NVIDIA GeForce RTX 4060 Ti",
        opt_level=5,
        tiling="full",
        headpad=0,
        workspace=0,
        appendix="2.4.1-dev16",
    )


def _activate_auto(tmp_path, cache_dir, **kwargs):
    return select.ensure_runtime_flavor(
        "auto",
        arch_name=kwargs.pop("arch_name", "RealESRGAN Compact"),
        params=kwargs.pop("params", 603532),
        width=854,
        height=480,
        frames=kwargs.pop("frames", 240),
        cache_dir=cache_dir,
        identity_factory=_identity,
        app_root=tmp_path,
        env={},
        **kwargs,
    )


def test_auto_short_clip_selects_rtx_when_both_stacks_installed(tmp_path):
    app = _make_root(tmp_path, "standard", "rtx")
    _metadata(app, "standard", trt="11.4.0.106", tt="2.15.0+cu132")
    _metadata(app, "rtx", trt="1.7.1.116", tt="2.15.0+cu134")
    decision = _activate_auto(app, tmp_path / "models")
    assert decision.resolved == "rtx"
    assert tf.active_flavor() == "rtx"
    assert sys.path[0] == tf.vendor_root("rtx", app)


def test_auto_long_clip_selects_standard_for_compact_with_fresh_anchor(tmp_path):
    app = _make_root(tmp_path, "standard", "rtx")
    decision = _activate_auto(app, tmp_path / "models", frames=864_000)
    assert decision.resolved == "standard"
    assert "pays back" in decision.reason
    assert tf.active_flavor() == "standard"
    assert sys.path[0] == tf.vendor_root("standard", app)


def test_auto_prefers_a_cached_rtx_engine_even_when_standard_build_pays_back(tmp_path):
    app = _make_root(tmp_path, "standard", "rtx")
    _metadata(app, "standard", trt="11.4.0.106", tt="2.15.0+cu132")
    _metadata(app, "rtx", trt="1.7.1.116", tt="2.15.0+cu134")
    models = tmp_path / "models"
    models.mkdir()
    cached = _identity("rtx", "1.7.1.116", "2.15.0+cu134")
    (models / cached.filename()).write_bytes(b"cached engine")

    calls = []
    def factory(flavor, trt, tt):
        calls.append((flavor, trt, tt))
        return _identity(flavor, trt, tt)

    decision = select.ensure_runtime_flavor(
        "auto",
        arch_name="ESRGAN",
        params=16700867,
        width=854,
        height=480,
        frames=100_000,  # estimate alone would pick standard/best
        cache_dir=models,
        identity_factory=factory,
        app_root=app,
        env={},
    )
    assert decision.resolved == "rtx"
    assert "cached rtx" in decision.reason
    assert sys.path[0] == tf.vendor_root("rtx", app)
    assert ("rtx", "1.7.1.116", "2.15.0+cu134") in calls
    assert ("standard", "11.4.0.106", "2.15.0+cu132") in calls


def test_auto_without_metadata_still_uses_the_estimate_matrices(tmp_path, caplog):
    app = _make_root(tmp_path, "standard", "rtx")
    models = tmp_path / "models"
    models.mkdir()
    # Empty vendor roots: no versions, no cache hit, the estimate must still pick RTX
    # for a short clip rather than defaulting to standard at process start.
    decision = select.ensure_runtime_flavor(
        "auto", arch_name="RealESRGAN Compact", params=603532, width=854, height=480, frames=240,
        cache_dir=models, identity_factory=_identity, app_root=app, env={},
    )
    assert decision.resolved == "rtx"
    assert "not paid back" in decision.reason


def test_explicit_pin_wins_over_auto_estimate_and_never_switches(tmp_path):
    app = _make_root(tmp_path, "standard", "rtx")
    calls = []
    decision = select.ensure_runtime_flavor(
        "auto", arch_name="RealESRGAN Compact", params=603532,
        width=854, height=480, frames=240, cache_dir=tmp_path,
        identity_factory=lambda *a: calls.append(a),
        app_root=app, env={"RVE_TRT_FLAVOR": "standard"},
    )
    assert decision.resolved == "standard"
    assert "pinned" in decision.reason
    assert calls == []
    assert sys.path[0] == tf.vendor_root("standard", app)


def test_single_installed_stack_is_selected_without_deferring(tmp_path):
    app = _make_root(tmp_path, "rtx")
    decision = select.ensure_runtime_flavor(
        "auto", arch_name="RealESRGAN Compact", params=603532,
        width=854, height=480, frames=240, cache_dir=tmp_path,
        identity_factory=lambda *a: None, app_root=app, env={},
    )
    assert decision.resolved == "rtx"
    assert sys.path[0] == tf.vendor_root("rtx", app)


def test_existing_active_decision_is_preserved_and_root_is_bootstrapped(tmp_path):
    app = _make_root(tmp_path, "standard", "rtx")
    tf.set_active_decision(tf.TrtFlavorDecision(
        "standard", "standard", "tensorrt", False, "entry point decided",
    ))
    decision = select.ensure_runtime_flavor(
        "auto", arch_name="RealESRGAN Compact", params=603532,
        width=854, height=480, frames=240, cache_dir=tmp_path,
        identity_factory=lambda *a: None, app_root=app, env={},
    )
    assert decision.resolved == "standard"
    assert decision.reason == "entry point decided"
    assert sys.path[0] == tf.vendor_root("standard", app)
