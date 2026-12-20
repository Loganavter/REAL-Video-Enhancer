"""TensorRT stack selection (standard vs RTX), vendor root bootstrap and import order.

Pure-stdlib tests: no torch, torch_tensorrt, tensorrt or GPU is imported from the real
environment; where the backend modules need a runtime, fake modules are installed in
sys.modules for the duration of the test.
"""
from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
FLAVOR_PATH = REPO / "backend" / "src" / "pytorch" / "trt_flavor.py"


def _load_flavor_module():
    spec = importlib.util.spec_from_file_location("rve_trt_flavor_under_test", FLAVOR_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


tf = _load_flavor_module()


def _make_root(tmp_path: Path, *flavors: str) -> Path:
    for flavor in flavors:
        (tmp_path / "vendor" / tf.VENDOR_DIR_NAMES[flavor]).mkdir(parents=True, exist_ok=True)
    return tmp_path


# --- vendor root path derivation ------------------------------------------------------------------
def test_vendor_roots_use_the_frozen_directory_names():
    app = Path("/opt/rve")
    assert tf.vendor_root("standard", app) == os.path.abspath(
        os.path.join("/opt/rve", "vendor", "trt-standard-2.15.0")
    )
    assert tf.vendor_root("rtx", app) == os.path.abspath(
        os.path.join("/opt/rve", "vendor", "trt-rtx-2.15.0")
    )
    with pytest.raises(ValueError):
        tf.vendor_root("auto", app)


def test_default_app_root_is_the_repo_root():
    assert tf.vendor_root("standard") == str(REPO / "vendor" / "trt-standard-2.15.0")
    assert tf.vendor_root("rtx") == str(REPO / "vendor" / "trt-rtx-2.15.0")


# --- availability detection ----------------------------------------------------------------------
def test_available_flavors_both_only_one_or_neither(tmp_path):
    both = _make_root(tmp_path / "both", "standard", "rtx")
    assert tf.available_flavors(both) == ("standard", "rtx")

    standard_only = _make_root(tmp_path / "std", "standard")
    assert tf.available_flavors(standard_only) == ("standard",)

    rtx_only = _make_root(tmp_path / "rtx", "rtx")
    assert tf.available_flavors(rtx_only) == ("rtx",)

    neither = tmp_path / "none"
    neither.mkdir()
    assert tf.available_flavors(neither) == ()


# --- preflight mapping and env pin / fallback ----------------------------------------------------
def test_resolved_preflight_maps_fast_to_rtx_best_to_standard(tmp_path):
    app = _make_root(tmp_path, "standard", "rtx")
    fast = tf.resolve_flavor("fast", app_root=app, env={})
    assert (fast.requested, fast.resolved, fast.runtime_package, fast.fallback) == (
        "rtx", "rtx", "tensorrt_rtx", False)
    best = tf.resolve_flavor("best", app_root=app, env={})
    assert (best.requested, best.resolved, best.runtime_package, best.fallback) == (
        "standard", "standard", "tensorrt", False)


def test_auto_without_a_resolved_policy_prefers_standard_then_rtx_only(tmp_path):
    both = _make_root(tmp_path / "both", "standard", "rtx")
    chosen = tf.resolve_flavor("auto", app_root=both, env={})
    assert chosen.resolved == "standard" and not chosen.fallback
    rtx_only = _make_root(tmp_path / "rtx", "rtx")
    chosen_rtx = tf.resolve_flavor("auto", app_root=rtx_only, env={})
    assert chosen_rtx.resolved == "rtx" and not chosen_rtx.fallback


def test_missing_requested_flavor_under_auto_falls_back_with_one_clear_log_line(tmp_path, caplog):
    app = _make_root(tmp_path, "standard")
    caplog.set_level(logging.WARNING, logger="RVE")
    decision = tf.resolve_flavor("fast", app_root=app, env={"RVE_TRT_FLAVOR": "auto"})
    assert decision.requested == "rtx"
    assert decision.resolved == "standard"
    assert decision.fallback is True
    assert "rtx" in decision.reason and "standard" in decision.reason
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 1
    assert "rtx" in messages[0] and "standard" in messages[0]
    assert "falling back" in messages[0]


def test_explicit_pin_uses_that_stack_even_when_preflight_asks_other(tmp_path):
    app = _make_root(tmp_path, "standard", "rtx")
    pinned = tf.resolve_flavor("best", app_root=app, env={"RVE_TRT_FLAVOR": "rtx"})
    assert pinned.resolved == "rtx" and not pinned.fallback
    pinned_std = tf.resolve_flavor("fast", app_root=app, env={"RVE_TRT_FLAVOR": "standard"})
    assert pinned_std.resolved == "standard" and not pinned_std.fallback


def test_explicit_pin_missing_stack_fails_actionably_never_switches(tmp_path):
    only_standard = _make_root(tmp_path / "std", "standard")
    with pytest.raises(tf.FlavorUnavailableError) as exc:
        tf.resolve_flavor("best", app_root=only_standard, env={"RVE_TRT_FLAVOR": "rtx"})
    message = str(exc.value)
    assert "rtx" in message and "RVE_TRT_FLAVOR" in message
    assert tf.VENDOR_DIR_NAMES["rtx"] in message

    only_rtx = _make_root(tmp_path / "rtx", "rtx")
    with pytest.raises(tf.FlavorUnavailableError):
        tf.resolve_flavor("fast", app_root=only_rtx, env={"RVE_TRT_FLAVOR": "standard"})


def test_neither_stack_fails_with_install_message(tmp_path):
    app = tmp_path / "empty"
    app.mkdir()
    with pytest.raises(tf.FlavorUnavailableError) as exc:
        tf.resolve_flavor("auto", app_root=app, env={"RVE_TRT_FLAVOR": "auto"})
    message = str(exc.value)
    assert "install" in message.lower()
    assert tf.VENDOR_DIR_NAMES["standard"] in message
    assert tf.VENDOR_DIR_NAMES["rtx"] in message


def test_unknown_env_value_is_an_error(tmp_path):
    app = _make_root(tmp_path, "standard")
    with pytest.raises(ValueError):
        tf.resolve_flavor("auto", app_root=app, env={"RVE_TRT_FLAVOR": "turbo"})


def test_legacy_installed_runtime_fallback_only_without_vendor_roots(tmp_path, monkeypatch):
    app = tmp_path / "empty"
    app.mkdir()
    monkeypatch.setattr(tf, "installed_runtime_flavor", lambda: tf.FLAVOR_STANDARD)

    decision = tf.legacy_runtime_decision(app_root=app, env={"RVE_TRT_FLAVOR": "auto"})
    assert decision is not None
    assert decision.resolved == tf.FLAVOR_STANDARD
    assert decision.runtime_package == "tensorrt"
    assert "already-installed" in decision.reason

    # A hard pin still requires its vendor root; an installed root keeps the
    # normal vendor path instead of silently falling back to site-packages.
    assert tf.legacy_runtime_decision(
        app_root=app, env={"RVE_TRT_FLAVOR": "standard"}
    ) is None
    with_root = _make_root(tmp_path / "root", "standard")
    assert tf.legacy_runtime_decision(
        app_root=with_root, env={"RVE_TRT_FLAVOR": "auto"}
    ) is None


# --- bootstrap inserts exactly one vendor root ---------------------------------------------------
def test_bootstrap_inserts_one_vendor_root_and_removes_the_other(tmp_path, monkeypatch):
    app = _make_root(tmp_path, "standard", "rtx")
    std_root = tf.vendor_root("standard", app)
    rtx_root = tf.vendor_root("rtx", app)
    original = list(sys.path)
    monkeypatch.setattr(sys, "path", [std_root, "/somewhere", std_root, rtx_root, "/elsewhere"])
    try:
        inserted = tf.bootstrap_vendor_root("rtx", app_root=app)
        assert inserted == rtx_root
        assert sys.path[0] == rtx_root
        assert sys.path.count(rtx_root) == 1
        assert std_root not in sys.path
        # idempotent: a second call still leaves exactly one root first
        tf.bootstrap_vendor_root("rtx", app_root=app)
        assert sys.path.count(rtx_root) == 1 and sys.path[0] == rtx_root
    finally:
        sys.path[:] = original
    assert "RVE_TRT_FLAVOR" not in os.environ


def test_bootstrap_flavor_records_active_decision(tmp_path):
    app = _make_root(tmp_path / "b", "standard", "rtx")
    app2 = _make_root(tmp_path / "r", "rtx")
    original = list(sys.path)
    try:
        decision = tf.bootstrap_flavor(preflight="fast", app_root=app2, env={"RVE_TRT_FLAVOR": "auto"})
        assert decision.resolved == "rtx"
        assert tf.active_flavor() == "rtx"
        assert sys.path[0] == tf.vendor_root("rtx", app2)
    finally:
        sys.path[:] = original
        tf.set_active_decision(None)


# --- BackendDetect import order (RTX-only: tensorrt before torch_tensorrt must fail) ------------
class _FakeRuntimeFinder:
    def __init__(self, order, *, proxy_package):
        self.order = order
        self.proxy_package = proxy_package
        self.failed = False

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in ("torch_tensorrt", "tensorrt"):
            return None
        finder = self

        class Loader:
            def create_module(self, spec):
                return None

            def exec_module(self, module):
                finder.order.append(fullname)
                if fullname == "torch_tensorrt":
                    module.__version__ = "2.15.0"
                    module._TensorRTProxyModule = SimpleNamespace(package_name=finder.proxy_package)
                else:
                    if "torch_tensorrt" not in sys.modules:
                        finder.failed = True
                        raise ImportError("tensorrt is only available after torch_tensorrt (RTX alias)")
                    module.__version__ = "10.15.0"

        return importlib.util.spec_from_loader(fullname, Loader(), origin="fake")


def _fake_torch_modules():
    torch = types.ModuleType("torch")
    torch.__version__ = "2.9.0+cu128"
    torch.float16 = object()
    torch.float32 = object()
    torch.float = object()
    torch.float64 = object()
    torch.bfloat16 = object()
    torch.xpu = SimpleNamespace(is_available=lambda: False)
    torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))
    torch.cuda = SimpleNamespace(is_available=lambda: False)
    torchvision = types.ModuleType("torchvision")
    torchvision.__version__ = "0.24.0"
    return {"torch": torch, "torchvision": torchvision}


def test_backend_detect_imports_torch_tensorrt_before_tensorrt_on_rtx_only(tmp_path, monkeypatch):
    app = _make_root(tmp_path, "rtx")
    rtx_root = tf.vendor_root("rtx", app)
    order = []
    finder = _FakeRuntimeFinder(order, proxy_package="tensorrt_rtx")
    fakes = _fake_torch_modules()
    saved_path = list(sys.path)
    for name, module in fakes.items():
        monkeypatch.setitem(sys.modules, name, module)
    for name in ("torch_tensorrt", "tensorrt"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    try:
        backend_detect = importlib.import_module("backend.src.utils.backend_detect")
        detect = backend_detect.BackendDetect(app_root=app, env={"RVE_TRT_FLAVOR": "auto"})
        assert not finder.failed, "tensorrt was imported before torch_tensorrt on an RTX-only stack"
        assert order == ["torch_tensorrt", "tensorrt"]
        assert detect.get_tensorrt() == "10.15.0"
        assert detect.get_tensorrt_flavor() == "rtx"
        assert detect.get_torch_tensorrt() == "2.15.0"
        assert detect.get_tensorrt_runtime_package() == "tensorrt_rtx"
        assert sys.path[0] == rtx_root
    finally:
        sys.path[:] = saved_path
        sys.modules.pop("torch_tensorrt", None)
        sys.modules.pop("tensorrt", None)
        tf.set_active_decision(None)


# --- --list_backends additive report keeps legacy parsers working --------------------------------
def test_tensorrt_report_lines_keep_legacy_parsers_compatible():
    backend_detect = importlib.import_module("backend.src.utils.backend_detect")
    lines = backend_detect.format_tensorrt_report_lines(
        "10.15.0", flavor="rtx", torch_tensorrt_version="2.15.0",
        flavors_available=("standard", "rtx"),
    )
    assert any(line == "TensorRT Version: 10.15.0" for line in lines)
    assert "TensorRT Flavor: rtx" in lines
    assert "TensorRT Torch-TensorRT Version: 2.15.0" in lines
    assert "TensorRT Flavors Available: standard,rtx" in lines
    assert "TensorRT RTX Available: true" in lines
    assert "TensorRT Standard Available: true" in lines
    # no brackets in additive lines: BackendHandler parses from the FIRST '[' to the matching ']'
    assert not any("[" in line or "]" in line for line in lines)

    report = "\n".join(lines) + (
        "\nPyTorch Version: 2.9.0+cu128\nPyTorch GPU 0: NVIDIA GeForce RTX 4060 Ti\n"
        "NCNN Version: 20220729\nNCNN GPU 0: NVIDIA GeForce RTX 4060 Ti\n"
        "Half precision support: True\nAvailable Backends: ['tensorrt', 'pytorch (cuda)', 'ncnn']"
    )
    start = report.find("[")
    end = report.find("]") + 1
    assert eval(report[start:end]) == ["tensorrt", "pytorch (cuda)", "ncnn"]
    # startup.parse_backend_report counts GPU lines and reads the half-precision line; the
    # additive TensorRT lines must not add matches for those (checked in tests/telemetry/
    # test_log_live_status.py where the UI module may be imported).


# --- RIFE plumbing (structural: the module imports torch at top, so inspect the AST) ------------
def test_rife_accepts_and_forwards_preflight_and_flavor():
    import ast
    source = (REPO / "backend" / "src" / "pytorch" / "interpolate_rife.py").read_text()
    tree = ast.parse(source)
    rife = next(node for node in tree.body
                if isinstance(node, ast.ClassDef) and node.name == "InterpolateRifeTorch")
    init = next(node for node in rife.body
                if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    args = {arg.arg for arg in init.args.args} | {arg.arg for arg in init.args.kwonlyargs}
    assert {"preflight", "preflight_frames", "trt_flavor"} <= args

    handler_calls = [node for node in ast.walk(tree)
                     if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Name) and node.func.id == "TorchTensorRTHandler"]
    assert handler_calls
    keywords = {kw.arg for kw in handler_calls[0].keywords}
    assert {"preflight", "trt_flavor"} <= keywords
    build_calls = [node for node in ast.walk(tree)
                   if isinstance(node, ast.Call)
                   and isinstance(node.func, ast.Attribute)
                   and node.func.attr == "build_engine"]
    assert build_calls and all("kind" in {kw.arg for kw in call.keywords} for call in build_calls)
    assert "import tensorrt\n" not in source, "RIFE must let the bootstrapped handler import the runtime"
    assert "RIFE TensorRT uses float32" in source
    assert "self.dtype = torch.float32" in source
    factory = (REPO / "backend" / "src" / "pytorch" / "interpolate_torch.py").read_text()
    assert "def build_interpolation(" in factory


# --- Provenance records flavor and torch_tensorrt version ---------------------------------------
def test_provenance_versions_records_flavor_and_torch_tensorrt(monkeypatch):
    provenance = importlib.import_module("backend.src.utils.Provenance")
    flavor_mod = importlib.import_module("backend.src.pytorch.trt_flavor")
    fake_tt = types.ModuleType("torch_tensorrt")
    fake_tt.__version__ = "2.15.0"
    fake_trt = types.ModuleType("tensorrt")
    fake_trt.__version__ = "10.15.0"
    monkeypatch.setitem(sys.modules, "torch_tensorrt", fake_tt)
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.setattr(provenance, "_run", lambda *a, **k: None)
    flavor_mod.set_active_decision(
        flavor_mod.TrtFlavorDecision("rtx", "rtx", "tensorrt_rtx", False, "test")
    )
    try:
        found = provenance.versions()
        assert found["torch_tensorrt"] == "2.15.0"
        assert found["tensorrt_flavor"] == "rtx"
        stamped = provenance.stamp(".")
        assert stamped["tensorrt_flavor"] == "rtx"
        assert stamped["torch_tensorrt"] == "2.15.0"
    finally:
        flavor_mod.set_active_decision(None)


# --- deferred auto bootstrap, metadata versions and activation ----------------------------------
def test_auto_is_deferred_only_with_both_stacks_and_no_pin(tmp_path):
    both = _make_root(tmp_path / "both", "standard", "rtx")
    assert tf.flavor_deferred("auto", app_root=both, env={}) is True
    assert tf.flavor_deferred("turbo", app_root=both, env={}) is True
    assert tf.flavor_deferred("fast", app_root=both, env={}) is False
    assert tf.flavor_deferred("best", app_root=both, env={}) is False
    assert tf.flavor_deferred("auto", app_root=both, env={"RVE_TRT_FLAVOR": "standard"}) is False
    assert tf.flavor_deferred("auto", app_root=both, env={"RVE_TRT_FLAVOR": "rtx"}) is False

    standard_only = _make_root(tmp_path / "std", "standard")
    rtx_only = _make_root(tmp_path / "rtx", "rtx")
    empty = tmp_path / "empty"
    empty.mkdir()
    for app in (standard_only, rtx_only, empty):
        assert tf.flavor_deferred("auto", app_root=app, env={}) is False


def test_stack_versions_read_dist_info_without_importing(tmp_path):
    app = _make_root(tmp_path, "standard", "rtx")
    for flavor, trt, tt, trt_name, tt_name in (
        ("standard", "11.4.0.106", "2.15.0+cu132", "tensorrt", "torch_tensorrt"),
        ("rtx", "1.7.1.116", "2.15.0+cu134", "tensorrt_rtx", "torch-tensorrt-rtx"),
    ):
        root = Path(tf.vendor_root(flavor, app))
        for name, version in ((trt_name, trt), (tt_name, tt)):
            info = root / f"{name.replace('-', '_')}-{version}.dist-info"
            info.mkdir(parents=True)
            (info / "METADATA").write_text(
                f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
                encoding="utf-8",
            )
    assert tf.stack_versions("standard", app) == ("11.4.0.106", "2.15.0+cu132")
    assert tf.stack_versions("rtx", app) == ("1.7.1.116", "2.15.0+cu134")

    bare = _make_root(tmp_path / "bare", "standard")
    assert tf.stack_versions("standard", bare) == (None, None)
    with pytest.raises(ValueError):
        tf.stack_versions("auto", bare)


def test_stack_versions_fall_back_to_directory_name_without_metadata(tmp_path):
    app = _make_root(tmp_path, "rtx")
    root = Path(tf.vendor_root("rtx", app))
    (root / "tensorrt_rtx-1.7.1.116.dist-info").mkdir(parents=True)
    (root / "torch_tensorrt_rtx-2.15.0+cu134.dist-info").mkdir(parents=True)
    assert tf.stack_versions("rtx", app) == ("1.7.1.116", "2.15.0+cu134")


def test_activate_flavor_bootstraps_root_and_records_request_and_reason(tmp_path):
    app = _make_root(tmp_path, "standard", "rtx")
    original = list(sys.path)
    try:
        decision = tf.activate_flavor(
            "rtx", requested="rtx", reason="auto estimate chose fast", app_root=app,
        )
        assert decision.resolved == "rtx"
        assert decision.requested == "rtx"
        assert decision.runtime_package == "tensorrt_rtx"
        assert decision.fallback is False
        assert decision.reason == "auto estimate chose fast"
        assert tf.active_decision() == decision
        assert tf.active_flavor() == "rtx"
        assert sys.path[0] == tf.vendor_root("rtx", app)
        with pytest.raises(ValueError):
            tf.activate_flavor("auto", app_root=app)
    finally:
        sys.path[:] = original
        tf.set_active_decision(None)


def test_backend_detect_can_probe_torch_without_importing_tensorrt(tmp_path, monkeypatch):
    app = _make_root(tmp_path, "standard", "rtx")
    fakes = _fake_torch_modules()
    saved_path = list(sys.path)
    for name, module in fakes.items():
        monkeypatch.setitem(sys.modules, name, module)
    for name in ("torch_tensorrt", "tensorrt", "backend.src.utils.backend_detect"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    class _Explode:
        def find_spec(self, fullname, *args, **kwargs):
            if fullname in ("torch_tensorrt", "tensorrt"):
                raise AssertionError(f"{fullname} must not be imported by a torch-only probe")
            return None

    monkeypatch.setattr(sys, "meta_path", [_Explode(), *sys.meta_path])
    try:
        backend_detect = importlib.import_module("backend.src.utils.backend_detect")
        detect = backend_detect.BackendDetect(app_root=app, env={}, probe_tensorrt=False)
        assert detect.get_tensorrt() is None
        assert detect.get_torch_tensorrt() is None
        assert detect.pytorch_version == "2.9.0+cu128"
        assert detect.get_available_tensorrt_flavors() == ("standard", "rtx")
    finally:
        sys.path[:] = saved_path
        sys.modules.pop("backend.src.utils.backend_detect", None)


def test_interpolate_factory_call_does_not_duplicate_backend_or_drba_keywords():
    import ast
    source = (REPO / "backend/src/render_video.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    calls = [node for node in ast.walk(tree)
             if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute)
             and node.func.attr == "build_interpolation"]
    assert calls, "setupInterpolate no longer calls InterpolateFactory.build_interpolation"
    call = calls[0]
    assert len(call.args) >= 3
    keywords = {kw.arg for kw in call.keywords if kw.arg}
    assert "backend" not in keywords and "drba" not in keywords, (
        "build_interpolation receives backend/drba positionally; repeating them as keywords "
        "raises TypeError before RIFE can build")
    factory = (REPO / "backend/src/pytorch/interpolate_torch.py").read_text(encoding="utf-8")
    assert 'options.setdefault("backend", backend)' in factory
    assert 'options.setdefault("drba", drba)' in factory


def test_model_loaders_resolve_auto_flavor_before_importing_tensorrt_handler():
    for rel in ("backend/src/pytorch/upscale_torch.py",
                "backend/src/pytorch/interpolate_rife.py"):
        source = (REPO / rel).read_text(encoding="utf-8")
        assert "ensure_runtime_flavor(" in source, rel
        assert source.index("ensure_runtime_flavor(") < source.index(
            "from . import tensor_rt_handler"), (
            f"{rel} imports the TensorRT handler before resolving the deferred auto flavor")
    torch_utils_source = (REPO / "backend/src/pytorch/torch_utils.py").read_text(encoding="utf-8")
    assert "BackendDetect(probe_tensorrt=False)" in torch_utils_source, (
        "torch_utils must not import the TensorRT runtime at module import time")
