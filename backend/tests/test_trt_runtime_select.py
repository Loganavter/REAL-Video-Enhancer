"""Auto flavor selection before runtime import: cache-aware, pure-stdlib tests.

No torch / torch_tensorrt / tensorrt / GPU is imported or launched here; the helper and
engine-identity modules are pure stdlib and operate on temporary vendor roots.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

tf = importlib.import_module("backend.rve_backend.pytorch.trt_flavor")
select = importlib.import_module("backend.rve_backend.pytorch.trt_runtime_select")
cache = importlib.import_module("backend.rve_backend.pytorch.trt_engine_cache")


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


# --- channel-root-aware deferred stack selection (W2B) --------------------------------------------
def _runtime_roots():
    module = tf._runtime_roots_module()
    if module is not None:
        return module
    return importlib.import_module("backend.rve_backend.utils.runtime_roots")


def _channel_app(tmp_path: Path, *, flavors=("standard", "rtx"), channel_id="chan"):
    import json

    rr = _runtime_roots()
    app = tmp_path / "app"
    channel = app / "runtimes" / channel_id
    channel.mkdir(parents=True)
    marker = {
        "schema": 1,
        "kind": "channel",
        "id": channel_id,
        "manifest_digest": "a" * 64,
        "lock_target": "linux-x86_64-py312",
        "lock_path": f"runtime/locks/{channel_id}/linux-x86_64-py312.txt",
        "lock_sha256": "b" * 64,
        "packages": [{"name": "torch", "version": "2.15.0", "sha256": "c" * 64}],
        "installed_at": "2026-12-22T00:00:00+00:00",
        "source_distributions": [],
        "verified": True,
    }
    (channel / rr.MARKER_NAME).write_text(json.dumps(marker), encoding="utf-8")
    for flavor in flavors:
        root = app / "vendor" / tf.VENDOR_DIR_NAMES[flavor]
        root.mkdir(parents=True)
        stack_marker = {
            **marker,
            "kind": "stack",
            "id": rr.STACK_IDS[flavor],
            "requires_channel": channel_id,
            "install_dir": f"vendor/{tf.VENDOR_DIR_NAMES[flavor]}",
        }
        (root / rr.MARKER_NAME).write_text(json.dumps(stack_marker), encoding="utf-8")
    return app, channel


def test_deferred_auto_with_active_channel_keeps_channel_first_and_overlays_stack(tmp_path):
    rr = _runtime_roots()
    app, channel = _channel_app(tmp_path)
    _metadata(app, "standard", trt="11.4.0.106", tt="2.15.0+cu132")
    _metadata(app, "rtx", trt="1.7.1.116", tt="2.15.0+cu134")
    rr.reset_active_roots()
    rr.activate_roots("chan", app_root=app)
    try:
        decision = _activate_auto(app, tmp_path / "models")
        assert decision.resolved == "rtx"
        assert sys.path[0] == str(channel)
        assert sys.path[1] == tf.vendor_root("rtx", app)
        assert tf.vendor_root("standard", app) not in sys.path
        assert sys.path.count(str(channel)) == 1
        assert rr.active_roots() == [str(channel), tf.vendor_root("rtx", app)]
        assert rr.active_stack_flavor() == "rtx"
        assert rr.active_channel_root() == str(channel)
    finally:
        rr.reset_active_roots()


def test_channel_active_explicit_pin_missing_stack_refuses_and_keeps_channel_root(tmp_path):
    rr = _runtime_roots()
    app, channel = _channel_app(tmp_path, flavors=("standard",))
    rr.reset_active_roots()
    rr.activate_roots("chan", app_root=app)
    try:
        with pytest.raises(tf.FlavorUnavailableError) as exc:
            select.ensure_runtime_flavor(
                "auto", arch_name="RealESRGAN Compact", params=603532,
                width=854, height=480, frames=240, app_root=app,
                env={"RVE_TRT_FLAVOR": "rtx"},
            )
        assert "RVE_TRT_FLAVOR" in str(exc.value) and "rtx" in str(exc.value)
        assert sys.path[0] == str(channel)
        assert tf.vendor_root("standard", app) not in sys.path
        assert tf.active_decision() is None
    finally:
        rr.reset_active_roots()


def test_channel_active_existing_decision_overlays_stack_after_channel(tmp_path):
    rr = _runtime_roots()
    app, channel = _channel_app(tmp_path, flavors=("rtx",))
    rr.reset_active_roots()
    rr.activate_roots("chan", app_root=app)
    tf.set_active_decision(tf.TrtFlavorDecision(
        "rtx", "rtx", "tensorrt_rtx", False, "entry point decided",
    ))
    try:
        decision = select.ensure_runtime_flavor(
            "auto", arch_name="RealESRGAN Compact", params=603532,
            width=854, height=480, frames=240, cache_dir=tmp_path,
            identity_factory=lambda *a: None, app_root=app, env={},
        )
        assert decision.resolved == "rtx"
        assert decision.reason == "entry point decided"
        assert sys.path[0] == str(channel)
        assert sys.path[1] == tf.vendor_root("rtx", app)
    finally:
        rr.reset_active_roots()
