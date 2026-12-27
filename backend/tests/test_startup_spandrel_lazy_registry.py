"""Startup laziness of the spandrel architecture registry.

Pure stdlib + fake torch/safetensors in fresh subprocesses: plain imports of
`rve_backend.pytorch.spandrel` and the upscale wrapper must not request any
`rve_backend.pytorch.spandrel.architectures.*` package, while registry API, ordering,
detection and loading keep their semantics when entries resolve on first use.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent

# Shared prelude: minimal fake runtime packages + a meta-path finder that records
# every requested module name and synthesises fake architecture packages on demand.
_PRELUDE = r'''
import json, sys, types, importlib.util

class _Anything:
    def __call__(self, *args, **kwargs):
        if len(args) == 1 and not kwargs and callable(args[0]) and not isinstance(args[0], type):
            return args[0]
        return _Anything()
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _Anything()
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def __getitem__(self, item): return _Anything()
    def __iter__(self): return iter(())
    def __bool__(self): return False

class _ModuleBase:
    def __init__(self, *a, **k): pass
    def __call__(self, *a, **k): return _Anything()

class _FakeModule(types.ModuleType):
    def __init__(self, name, package=False):
        super().__init__(name)
        if package:
            self.__path__ = []
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = _Anything()
        setattr(self, name, value)
        return value

class _FakeNN(_FakeModule):
    def __init__(self, name):
        super().__init__(name, package=True)
        self.Module = _ModuleBase
        self.Sequential = type("Sequential", (_ModuleBase,), {})
        self.Conv2d = type("Conv2d", (_ModuleBase,), {})
        self.Parameter = type("Parameter", (_ModuleBase,), {})
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        cls = type(name, (_ModuleBase,), {})
        setattr(self, name, cls)
        return cls

STUB_ROOTS = frozenset(("torch", "torchvision", "cupy", "ncnn", "cv2",
                        "einops", "safetensors", "sympy"))

def _make_stub(fullname):
    if fullname == "torch.nn":
        return _FakeNN(fullname)
    mod = _FakeModule(fullname, True)
    if fullname == "torch":
        mod.Tensor = type("Tensor", (), {})
        mod.device = _Anything()
        mod.dtype = _Anything()
        mod.Stream = _Anything()
        mod.inference_mode = lambda *a, **k: (lambda f: f)
        mod.no_grad = lambda *a, **k: _Anything()
        mod.__version__ = "2.0.0-fake"
        mod.cuda = _FakeModule("torch.cuda")
        mod.cuda.is_available = lambda: False
        mod.backends = _FakeModule("torch.backends")
        mod.backends.mps = _FakeModule("torch.backends.mps")
        mod.backends.mps.is_available = lambda: False
        mod.xpu = _FakeModule("torch.xpu")
        mod.xpu.is_available = lambda: False
        mod.jit = _FakeModule("torch.jit")
        mod.autograd = _FakeModule("torch.autograd")
        mod.autograd.Function = type("Function", (), {})
    if fullname == "sympy":
        mod.false = False
    return mod

requested = []
fake_architectures = {}

class _StubLoader:
    def __init__(self, fullname): self.fullname = fullname
    def create_module(self, spec): return _make_stub(self.fullname)
    def exec_module(self, module): pass

class _FakeArchLoader:
    def __init__(self, fullname): self.fullname = fullname
    def create_module(self, spec):
        mod = _FakeModule(self.fullname, True)
        attr = self.fullname.rsplit(".", 1)[-1]
        if attr in fake_architectures:
            setattr(mod, attr + "Arch", fake_architectures[attr])
        return mod
    def exec_module(self, module): pass

class _RecordingFinder:
    def find_spec(self, fullname, path=None, target=None):
        requested.append(fullname)
        if fullname.startswith("rve_backend.pytorch.spandrel.architectures."):
            attr = fullname.rsplit(".", 1)[-1]
            if attr in fake_architectures:
                return importlib.util.spec_from_loader(
                    fullname, _FakeArchLoader(fullname), is_package=True
                )
        if fullname.split(".")[0] in STUB_ROOTS:
            return importlib.util.spec_from_loader(fullname, _StubLoader(fullname), is_package=True)
        return None

finder = _RecordingFinder()
sys.meta_path.insert(0, finder)


def arch_requests():
    return [n for n in requested if n.startswith("rve_backend.pytorch.spandrel.architectures.")]
'''


def _run(*parts: str) -> subprocess.CompletedProcess:
    script = _PRELUDE + "\n" + "\n".join(textwrap.dedent(p.lstrip("\n")) for p in parts)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), str(BACKEND_DIR)])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"probe failed ({proc.returncode})\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
    )
    return proc


# --- plain import traces ------------------------------------------------------------------------

FORBIDDEN_ON_PLAIN_IMPORT = (
    "rve_backend.pytorch.spandrel.architectures.",
    "einops.layers",
    "einops._torch_specific",
    "torch._dynamo",
    "torch._inductor",
    "torchvision",
    "cupy",
    "ncnn",
)


def test_plain_spandrel_import_requests_no_architecture_package():
    proc = _run(
        """
        import importlib
        import rve_backend.pytorch.spandrel as spandrel
        assert "MAIN_REGISTRY" in spandrel.__all__
        assert len(spandrel.MAIN_REGISTRY) == 44
        print("__RESULT__" + json.dumps({
            "requested": requested,
            "arch": arch_requests(),
            "src_modules": sorted(n for n in sys.modules if n.startswith("rve_backend.")),
        }))
        """
    )
    line = next(l for l in proc.stdout.splitlines() if l.startswith("__RESULT__"))
    data = json.loads(line[len("__RESULT__"):])
    assert data["arch"] == [], data["arch"]
    for forbidden in FORBIDDEN_ON_PLAIN_IMPORT:
        assert not any(n == forbidden or n.startswith(forbidden) for n in data["requested"]), (
            forbidden, data["requested"]
        )
    assert not any(n.startswith("rve_backend.pytorch.spandrel.architectures.")
                   for n in data["src_modules"])


def test_plain_wrapper_import_requests_no_architecture_package():
    proc = _run(
        """
        import rve_backend.pytorch.upscale_model_wrapper as wrapper
        print("__RESULT__" + json.dumps({
            "requested": requested,
            "arch": arch_requests(),
        }))
        """
    )
    line = next(l for l in proc.stdout.splitlines() if l.startswith("__RESULT__"))
    data = json.loads(line[len("__RESULT__"):])
    assert data["arch"] == [], data["arch"]
    for forbidden in FORBIDDEN_ON_PLAIN_IMPORT:
        assert not any(n == forbidden or n.startswith(forbidden) for n in data["requested"]), (
            forbidden, data["requested"]
        )


# --- registry public API and order -------------------------------------------------------------

EXPECTED_IDS = [
    "ArtCNN", "Compact", "SwiftSRGAN", "HAT", "GRL", "Swin2SR", "SwinIR",
    "GFPGAN", "RestoreFormer", "LaMa", "OmniSR", "SCUNet", "FBCNN", "Uformer",
    "RGT", "DAT", "CRAFT", "KBNet", "DITN", "MMRealSR", "SPAN", "RealCUGAN",
    "SAFMN", "SAFMNBCIE", "DCTLSA", "FFTformer", "NAFNet", "ATD",
    "MixDehazeNet", "DRUNet", "DnCNN", "IPT", "DRCT", "ESRGAN", "PLKSR",
    "RetinexFormer", "HVICIDNet", "SeemoRe", "MoSR", "sudo_SPANPlus",
    "SPANPlus", "Sebica", "RTMoSR", "RCAN",
]

DISPLAY_NAMES = {
    "ArtCNN": "ArtCNN",
    "Compact": "RealESRGAN Compact",
    "SwiftSRGAN": "Swift-SRGAN",
    "SAFMNBCIE": "SAFMN BCIE",
    "ATD": "ATD",
    "HVICIDNet": "HVI-CIDNet",
    "Sebica": "Sebica",
    "RTMoSR": "Real Time MoSR",
}


def test_main_registry_api_and_exact_order():
    proc = _run(
        """
        import rve_backend.pytorch.spandrel as sp
        reg = sp.MAIN_REGISTRY
        assert len(reg) == 44
        insertion = [entry.architecture.id for entry in reg.architectures("insertion")]
        detection = [entry.architecture.id for entry in reg.architectures("detection")]
        iterated = [entry.architecture.id for entry in reg]
        assert insertion == detection == iterated, "insertion and detection order diverged"
        assert reg.get("ArtCNN") is reg["ArtCNN"]
        assert reg.get("does_not_exist") is None
        assert "ArtCNN" in reg and "does_not_exist" not in reg
        copied = reg.copy()
        assert len(copied) == len(reg)
        assert [e.architecture.id for e in copied] == insertion
        for entry in reg:
            arch = entry.architecture
            assert entry.before == ()
            assert isinstance(arch, sp.Architecture)
            assert arch.id == arch.name or entry.architecture.id in (
                "Compact", "SwiftSRGAN", "SAFMNBCIE", "ATD", "HVICIDNet", "Sebica", "RTMoSR"
            )
        assert arch_requests() == [], arch_requests()
        print("__RESULT__" + json.dumps({
            "ids": insertion,
            "names": {e.architecture.id: e.architecture.name for e in reg},
        }))
        """
    )
    line = next(l for l in proc.stdout.splitlines() if l.startswith("__RESULT__"))
    data = json.loads(line[len("__RESULT__"):])
    assert data["ids"] == EXPECTED_IDS
    for key, expected in DISPLAY_NAMES.items():
        assert data["names"][key] == expected
    for key in EXPECTED_IDS:
        if key not in DISPLAY_NAMES:
            assert data["names"][key] == key


def test_all_lazy_entries_match_real_architecture_metadata():
    """Metadata parity for every entry; imports real packages with fake torch, no weights."""
    proc = _run(
        """
        import rve_backend.pytorch.spandrel as sp
        reg = sp.MAIN_REGISTRY
        assert arch_requests() == [], arch_requests()
        checked = 0
        for entry in reg:
            lazy = entry.architecture
            real = lazy.resolve()
            assert real.id == lazy.id, (lazy.id, real.id)
            assert real.name == lazy.name, (lazy.id, lazy.name, real.name)
            checked += 1
        assert checked == 44
        print("METADATA_PARITY_OK")
        """
    )
    assert "METADATA_PARITY_OK" in proc.stdout


def test_arch_registry_add_duplicates_before_and_circular_order():
    proc = _run(
        """
        import rve_backend.pytorch.spandrel as sp
        from rve_backend.pytorch.spandrel.__helpers.registry import _LazyArchitecture

        class ConcreteArch(sp.Architecture):
            def load(self, state_dict):
                return None

        def arch(name, before=()):
            return sp.ArchSupport(ConcreteArch(id=name, detect=lambda d: False),
                                  lambda d: False, before)

        reg = sp.ArchRegistry()
        added = reg.add(arch("A"), arch("B", ("A",)), arch("C"))
        assert [a.architecture.id for a in added] == ["A", "B", "C"]
        assert [a.architecture.id for a in reg.architectures("insertion")] == ["A", "B", "C"]
        assert [a.architecture.id for a in reg.architectures("detection")] == ["B", "A", "C"]
        assert [a.architecture.id for a in reg] == ["A", "B", "C"]

        try:
            reg.add(arch("A"))
        except sp.DuplicateArchitectureError:
            pass
        else:
            raise AssertionError("expected DuplicateArchitectureError")
        before_copy = reg.copy()
        assert reg.add(arch("A"), ignore_duplicates=True) == []
        assert [a.architecture.id for a in reg.architectures("insertion")] == ["A", "B", "C"]

        try:
            reg.add(arch("D", ("E",)), arch("E", ("D",)))
        except ValueError as exc:
            assert "Circular dependency" in str(exc)
        else:
            raise AssertionError("expected circular dependency error")
        assert [a.architecture.id for a in reg.architectures("insertion")] == ["A", "B", "C"]
        assert before_copy.get("A") is reg.get("A")

        # Lazy support entries can be mixed with regular ones.
        lazy_entry = sp.ArchSupport.lazy(id="LazyOne", module=".does_not_matter",
                                         class_name="LazyOneArch")
        assert isinstance(lazy_entry.architecture, sp.Architecture)
        assert lazy_entry.architecture.id == "LazyOne"
        assert lazy_entry.architecture.name == "LazyOne"
        assert arch_requests() == []

        # Registry copy-on-write: adding to a copy leaves the original intact.
        clone = reg.copy()
        clone.add(lazy_entry)
        assert len(reg) == 3 and len(clone) == 4
        assert "LazyOne" not in reg and "LazyOne" in clone
        print("REGISTRY_API_OK")
        """
    )
    assert "REGISTRY_API_OK" in proc.stdout


# --- lazy detection / load behaviour -----------------------------------------------------------

_FAKE_ARCH_SHIM = textwrap.dedent(r'''
    from rve_backend.pytorch.spandrel.__helpers.model_descriptor import (
        Architecture, ImageModelDescriptor, StateDict,
    )

    class _FakeTorchModule:
        def load_state_dict(self, sd): pass
        def to(self, *a, **k): return self

    def make_arch(arch_id, key, order_log, scale=4):
        class DetectArch(Architecture):
            def __init__(self):
                super().__init__(id=arch_id, detect=lambda sd: key in sd)
            def load(self, sd):
                return ImageModelDescriptor(
                    _FakeTorchModule(), sd, self, purpose="SR", tags=[],
                    supports_half=True, supports_bfloat16=True,
                    scale=scale, input_channels=3, output_channels=3,
                )
        return DetectArch
''')


def test_detection_imports_candidates_in_order_and_stops_at_match():
    proc = _run(
        _FAKE_ARCH_SHIM,
        r'''
        import rve_backend.pytorch.spandrel as sp
        from rve_backend.pytorch.spandrel.__helpers.registry import ArchSupport

        # Replace MAIN_REGISTRY entries with pure stdlib fake detection functions;
        # no architecture package needs importing to check detection order.
        class ConcreteArch(sp.Architecture):
            def load(self, state_dict):
                return ("loaded", self.id)

        registry = sp.ArchRegistry()
        seen = []
        reg_calls = []
        for name in ("First", "Second", "Third"):
            def make_detect(n):
                def detect(state_dict):
                    reg_calls.append(n)
                    return state_dict.get("kind") == n
                return detect
            registry.add(sp.ArchSupport(
                ConcreteArch(id=name, detect=make_detect(name)),
                make_detect(name),
            ))
        assert registry.load({"kind": "Second"}) == ("loaded", "Second")
        assert reg_calls == ["First", "Second"], reg_calls
        try:
            registry.load({"kind": "Unknown"})
        except sp.UnsupportedModelError:
            pass
        else:
            raise AssertionError("expected UnsupportedModelError")
        assert reg_calls == ["First", "Second", "First", "Second", "Third"], reg_calls

        # Now exercise a real lazy architecture entry via a synthesised package.
        class FakeDesc:
            def to(self, device): return ("to", device)

        class FakeArch:
            id = "ArtCNN"
            name = "ArtCNN"
            def detect(self, sd):
                seen.append("detect")
                return "artcnn_marker" in sd
            def load(self, sd):
                seen.append("load")
                return FakeDesc()

        fake_architectures["ArtCNN"] = FakeArch
        loader = sp.ModelLoader("cpu")
        assert loader.registry is sp.MAIN_REGISTRY
        result = loader.load_from_state_dict({"module.artcnn_marker": 1})
        assert result == ("to", loader.device), result
        assert seen == ["detect", "load"], seen
        assert "rve_backend.pytorch.spandrel.architectures.ArtCNN" in arch_requests()
        assert len([n for n in arch_requests() if "." not in n[len("rve_backend.pytorch.spandrel.architectures."):]]) == 1
        print("LAZY_DETECTION_LOAD_OK")
        '''
    )
    assert "LAZY_DETECTION_LOAD_OK" in proc.stdout


def test_unsupported_state_dict_stops_before_importing_every_architecture():
    proc = _run(
        _FAKE_ARCH_SHIM,
        r'''
        import rve_backend.pytorch.spandrel as sp
        from rve_backend.pytorch.spandrel.__helpers.registry import ArchSupport

        # A small custom registry of lazy entries: detection imports in order and
        # raises UnsupportedModelError after the last candidate without importing
        # any architecture beyond those candidates.
        calls = []
        for name, key in (("Alpha", "alpha_key"), ("Beta", "beta_key")):
            class Arch:
                def __init__(self, n=name, k=key):
                    self.id = n
                    self.name = n
                    self._k = k
                def detect(self, sd):
                    calls.append(self.id)
                    return self._k in sd
                def load(self, sd):
                    return ("loaded", self.id)
            fake_architectures[name] = Arch

        reg = sp.ArchRegistry()
        reg.add(
            ArchSupport.lazy(id="Alpha", module="..architectures.Alpha", class_name="AlphaArch"),
            ArchSupport.lazy(id="Beta", module="..architectures.Beta", class_name="BetaArch"),
        )
        assert arch_requests() == []
        assert reg.load({"alpha_key": 1}) == ("loaded", "Alpha")
        assert calls == ["Alpha"]
        assert arch_requests() == ["rve_backend.pytorch.spandrel.architectures.Alpha"]
        try:
            reg.load({"beta_key": 1})
        except sp.UnsupportedModelError:
            raise AssertionError("Beta should have matched")
        else:
            pass
        assert reg.load({"beta_key": 1}) == ("loaded", "Beta")
        assert arch_requests() == [
            "rve_backend.pytorch.spandrel.architectures.Alpha",
            "rve_backend.pytorch.spandrel.architectures.Beta",
        ]
        try:
            sp.ModelLoader("cpu", reg).load_from_state_dict({"nothing": 1})
        except sp.UnsupportedModelError:
            pass
        else:
            raise AssertionError("expected UnsupportedModelError")
        assert arch_requests() == [
            "rve_backend.pytorch.spandrel.architectures.Alpha",
            "rve_backend.pytorch.spandrel.architectures.Beta",
        ], arch_requests()
        print("UNSUPPORTED_LAZY_OK")
        '''
    )
    assert "UNSUPPORTED_LAZY_OK" in proc.stdout


def test_canonicalization_runs_before_lazy_detection():
    proc = _run(
        _FAKE_ARCH_SHIM,
        r'''
        import rve_backend.pytorch.spandrel as sp
        seen = []

        class Arch:
            id = "ArtCNN"
            name = "ArtCNN"
            def detect(self, sd):
                seen.append(dict(sd))
                return "module.depth_to_space.upscale.0.bias" in sd
            def load(self, sd):
                return types.SimpleNamespace(
                    keys=sorted(sd), to=lambda device: ("loaded", sorted(sd))
                )

        fake_architectures["ArtCNN"] = Arch
        result = sp.ModelLoader("cpu").load_from_state_dict({
            "state_dict": {"netG.module.depth_to_space.upscale.0.bias": 1}
        })
        assert result == ("loaded", ["module.depth_to_space.upscale.0.bias"]), result
        assert seen == [{"module.depth_to_space.upscale.0.bias": 1}], seen
        print("CANONICALIZE_LAZY_OK")
        '''
    )
    assert "CANONICALIZE_LAZY_OK" in proc.stdout
