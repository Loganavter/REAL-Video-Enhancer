"""Regression tests for the wrapper load/probe and TensorRT export path.

Context (2026-12-21 audit):
* ``UpscaleModelWrapper.load_model`` and its probes used ``torch.inference_mode()``.
  Loading a state dict / probing inside inference mode left inference tensors on the
  model and made ``torch.export.export`` fail with "Inference tensors cannot be saved
  for backward" / "do not track version counter".
* SPAN and SPANPlus ``Conv3XC`` kept folded weights in plain tensor attributes
  (``weight_concat`` / ``bias_concat``) and mutated parameters during an eval
  forward; ``torch.export`` lifted those attributes as constants.  The checkpoints
  carry ``sk.*``, ``conv.*`` and folded ``eval_conv.*`` state-dict keys; that layout
  and the folded forward math must stay compatible.
* ``pad_head_channels`` picked the first ``nn.Conv2d`` in module order, which for
  SPAN is the dead ``sk`` branch, so it could break the fold or log a false headpad
  value for a convolution eval never runs.

The pure-Python checks run without torch (source/AST guards).  The behavioural
tests require torch and are skipped by ``pytest.importorskip`` in the system
interpreter; the supervisor replays them on the app venv.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WRAPPER_PATH = ROOT / "backend" / "rve_backend" / "pytorch" / "upscale_model_wrapper.py"
SPAN_PATH = ROOT / "backend" / "rve_backend" / "pytorch" / "spandrel" / "architectures" / "SPAN" / "__arch" / "span.py"
SPANPLUS_PATH = (ROOT / "backend" / "rve_backend" / "pytorch" / "spandrel" / "architectures" / "SPANPlus"
                 / "__arch" / "spanplus.py")


def _torch():
    return pytest.importorskip("torch")


# --- pure-Python guards (run with or without torch) --------------------------------------------
def test_wrapper_has_no_inference_mode_calls_or_decorators():
    """Every load/probe path must avoid inference_mode; no_grad is used for forwards."""
    tree = ast.parse(WRAPPER_PATH.read_text(encoding="utf-8"))
    inference_uses = [
        node.lineno for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr == "inference_mode"
    ]
    assert inference_uses == [], (
        "torch.inference_mode must not wrap loading or probing; it creates inference "
        f"tensors that torch.export refuses (lines {inference_uses})")
    no_grad_uses = [
        node.lineno for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr == "no_grad"
    ]
    assert len(no_grad_uses) >= 3, no_grad_uses


def test_span_conv3xc_has_no_plain_concat_tensor_attributes():
    for path in (SPAN_PATH, SPANPLUS_PATH):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        attrs = {
            node.attr for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
        }
        for forbidden in ("weight_concat", "bias_concat"):
            assert forbidden not in attrs, f"{path.name} still carries .{forbidden}"


def test_span_mean_tensor_is_a_buffer_not_a_plain_attribute():
    source = SPAN_PATH.read_text(encoding="utf-8")
    assert 'register_buffer("mean_tensor"' in source or "register_buffer('mean_tensor'" in source
    assert "self.mean_tensor = mean_tensor" not in source


# --- torch model helpers -------------------------------------------------------------------------
def _conv3xc_classes(torch):
    from backend.rve_backend.pytorch.spandrel.architectures.SPAN.__arch.span import Conv3XC as SpanConv3XC
    from backend.rve_backend.pytorch.spandrel.architectures.SPANPlus.__arch.spanplus import Conv3XC as SpanPlusConv3XC
    return SpanConv3XC, SpanPlusConv3XC


def _build_model(torch, kind):
    if kind == "span":
        from backend.rve_backend.pytorch.spandrel.architectures.SPAN.__arch.span import SPAN
        torch.manual_seed(1)
        return SPAN(num_in_ch=3, num_out_ch=3, feature_channels=8, upscale=2)
    from backend.rve_backend.pytorch.spandrel.architectures.SPANPlus.__arch.spanplus import SPANPlus
    torch.manual_seed(2)
    upsampler = "dys" if kind == "spanplus_dys" else "ps"
    return SPANPlus(num_in_ch=3, num_out_ch=3, blocks=[1], feature_channels=8,
                    upscale=2, upsampler=upsampler)


def _plain_tensor_attributes(module, torch):
    """Tensor attributes on any module that are neither parameters nor buffers."""
    registered = {name for name, _ in module.named_parameters()}
    registered |= {name for name, _ in module.named_buffers()}
    found = []
    for module_name, submodule in module.named_modules():
        prefix = f"{module_name}." if module_name else ""
        for attr, value in vars(submodule).items():
            if isinstance(value, torch.Tensor) and f"{prefix}{attr}" not in registered:
                found.append(f"{prefix}{attr}")
    return sorted(found)


def _conv3xc_modules(model, classes):
    return [m for m in model.modules() if isinstance(m, classes)]


def _save_state_dict(torch, model, tmp_path, name):
    path = tmp_path / name
    torch.save(model.state_dict(), path)
    return str(path)


# --- SPAN / SPANPlus Conv3XC semantics ------------------------------------------------------------
@pytest.mark.parametrize("which", ["span", "spanplus"])
def test_conv3xc_eval_output_matches_the_folded_branch_formula(which):
    torch = _torch()
    torch.manual_seed(3)
    SpanConv3XC, SpanPlusConv3XC = _conv3xc_classes(torch)
    if which == "span":
        cls = SpanConv3XC
        conv = cls(c_in=6, c_out=8, gain1=2, s=1, relu=False)
    else:
        cls = SpanPlusConv3XC
        conv = cls(c_in=6, c_out=8, gain=2, s=1)
    for parameter in conv.parameters():
        if parameter.requires_grad:
            torch.nn.init.normal_(parameter, std=0.05)
    # Constructed in train mode, then switched to eval: the fold must be materialised
    # once by the eval transition, and use the same math as conv(pad(x)) + sk(x).
    conv.eval()
    x = torch.randn(1, 6, 8, 8)
    with torch.no_grad():
        reference = conv.conv(torch.nn.functional.pad(x, (1, 1, 1, 1), "constant", 0)) + conv.sk(x)
        output = conv(x)
    assert torch.allclose(output, reference, atol=1e-5, rtol=1e-4), (
        f"max diff {(output - reference).abs().max().item()}")
    assert _plain_tensor_attributes(conv, torch) == []


@pytest.mark.parametrize("kind", ["span", "spanplus_ps", "spanplus_dys"])
def test_checkpoint_state_dict_keys_roundtrip_and_no_plain_tensor_attributes(kind):
    torch = _torch()
    model = _build_model(torch, kind)
    model.eval()
    state = model.state_dict()
    assert any(k.endswith(".sk.weight") for k in state)
    assert any(".conv.0.weight" in k for k in state)
    assert any(k.endswith(".eval_conv.weight") for k in state)
    assert any(k.endswith(".eval_conv.bias") for k in state)
    assert not any("concat" in k for k in state)

    fresh = _build_model(torch, kind).train()
    result = fresh.load_state_dict(state, strict=True)
    assert list(result.missing_keys) == [] and list(result.unexpected_keys) == []
    fresh.eval()
    assert _plain_tensor_attributes(fresh, torch) == []


@pytest.mark.parametrize("kind", ["span", "spanplus_ps", "spanplus_dys"])
def test_loaded_eval_weights_are_preserved_and_eval_forward_does_not_mutate(kind):
    torch = _torch()
    SpanConv3XC, SpanPlusConv3XC = _conv3xc_classes(torch)
    classes = (SpanConv3XC, SpanPlusConv3XC)

    model = _build_model(torch, kind).train()
    state = model.state_dict()
    sentinel_weight = 0.0123
    sentinel_bias = 0.0456
    for key in list(state):
        if key.endswith(".eval_conv.weight"):
            state[key] = torch.full_like(state[key], sentinel_weight)
        elif key.endswith(".eval_conv.bias"):
            state[key] = torch.full_like(state[key], sentinel_bias)
    model.load_state_dict(state, strict=True)
    model.eval()

    convs = _conv3xc_modules(model, classes)
    assert convs, "expected at least one Conv3XC"
    for conv in convs:
        assert torch.all(conv.eval_conv.weight == sentinel_weight)
        assert torch.all(conv.eval_conv.bias == sentinel_bias)

    originals = []
    for conv in convs:
        originals.append((conv, conv.update_params))
        conv.update_params = lambda: (_ for _ in ()).throw(
            AssertionError("update_params called during an eval forward"))
    try:
        with torch.no_grad():
            output = model(torch.randn(1, 3, 8, 8))
    finally:
        for conv, original in originals:
            conv.update_params = original
    assert output.shape[0] == 1 and output.shape[1] == 3
    for conv in convs:
        assert torch.all(conv.eval_conv.weight == sentinel_weight)
        assert torch.all(conv.eval_conv.bias == sentinel_bias)
    assert _plain_tensor_attributes(model, torch) == []


@pytest.mark.parametrize("kind", ["span", "spanplus_ps", "spanplus_dys"])
def test_export_succeeds_and_matches_eager_output(kind):
    torch = _torch()
    model = _build_model(torch, kind).eval()
    assert _plain_tensor_attributes(model, torch) == []
    x = torch.randn(1, 3, 16, 16)
    with torch.no_grad():
        before = model(x)
    exported = torch.export.export(model, (x,))
    assert exported is not None
    with torch.no_grad():
        after = exported.module()(x)
    assert torch.allclose(before, after, atol=1e-4, rtol=1e-3)
    assert _plain_tensor_attributes(model, torch) == []


# --- wrapper policy / export path -----------------------------------------------------------------
def test_precision_probe_keeps_fp16_and_leaves_no_inference_tensors(monkeypatch):
    """A supported fp16 model must not fall back because of inference-mode tensors."""
    torch = _torch()
    from backend.rve_backend.pytorch import upscale_model_wrapper as wrapper_mod

    class TinyProbe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1, 3, 1, 1))

        def forward(self, x):
            return x * self.weight

    wrapper = object.__new__(wrapper_mod.UpscaleModelWrapper)
    wrapper._UpscaleModelWrapper__device = torch.device("cpu")
    wrapper._UpscaleModelWrapper__precision = torch.float16
    wrapper._UpscaleModelWrapper__supports_half = True
    wrapper._UpscaleModelWrapper__model = TinyProbe().to(dtype=torch.float16)
    wrapper.inference_helper = wrapper._UpscaleModelWrapper__model

    lines = []
    original = wrapper_mod.log
    monkeypatch.setattr(wrapper_mod, "log", lambda message, *a, **k: lines.append(str(message)))
    try:
        wrapper._UpscaleModelWrapper__test_model_precision()
    finally:
        wrapper_mod.log = original

    assert wrapper.get_precision() is torch.float16, lines
    assert not any("falling back" in line for line in lines), lines
    for parameter in wrapper.get_model().parameters():
        assert not parameter.is_inference()
        assert parameter.dtype is torch.float16


@pytest.mark.parametrize("kind,expected_arch,expected_headpad", [
    ("span", "SPAN", 0),
    ("spanplus_ps", "SPANPlus", 0),
    ("compact", "RealESRGAN Compact", 5),
])
def test_wrapper_loads_probes_and_exports_without_inference_mode(
        kind, expected_arch, expected_headpad, tmp_path, monkeypatch):
    torch = _torch()
    from backend.rve_backend.pytorch import upscale_model_wrapper as wrapper_mod

    if kind == "compact":
        from backend.rve_backend.pytorch.spandrel.architectures.Compact.__arch.srvgg import SRVGGNetCompact
        torch.manual_seed(4)
        # PReLU (the family's default): spandrel's Compact detector keys on `body.1.weight`,
        # which a ReLU activation does not have, so a relu-only fixture is not a loadable checkpoint.
        model = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=8, num_conv=2,
                                upscale=2, act_type="prelu").eval()
        filename = "tiny_compact.pth"
    else:
        model = _build_model(torch, kind).eval()
        filename = f"tiny_{kind}.pth"
    path = _save_state_dict(torch, model, tmp_path, filename)

    lines = []
    original = wrapper_mod.log
    monkeypatch.setattr(wrapper_mod, "log", lambda message, *a, **k: lines.append(str(message)))
    try:
        wrapper = wrapper_mod.UpscaleModelWrapper(path, torch.device("cpu"), torch.float32)
    finally:
        wrapper_mod.log = original

    assert wrapper.get_arch_name() == expected_arch
    assert wrapper.get_scale() == 2
    assert wrapper.get_precision() is torch.float32
    assert not any("falling back" in line for line in lines), lines
    assert not any("Inference tensors" in line for line in lines), lines
    assert wrapper.get_head_pad() == expected_headpad, lines
    if kind in ("span", "spanplus_ps"):
        assert any("head padding skipped" in line and "eval_conv" in line for line in lines), lines

    loaded = wrapper.get_model()
    pad_convs = [m for m in loaded.modules() if isinstance(m, wrapper_mod.PadInputConv)]
    assert bool(pad_convs) == (kind == "compact"), (kind, pad_convs)
    for parameter in loaded.parameters():
        assert not parameter.is_inference()
    assert _plain_tensor_attributes(loaded, torch) == []

    dummy = wrapper.get_dummy_input(16, 16)
    assert tuple(dummy.shape) == (1, 3, 16, 16)
    with torch.no_grad():
        eager = wrapper(dummy)
    exported = torch.export.export(loaded, (dummy,))
    assert exported is not None
    with torch.no_grad():
        exported_out = exported.module()(dummy)
    assert torch.allclose(eager, exported_out, atol=1e-4, rtol=1e-3)
