"""Static pin: an int8 knob that is read must reach the kernel the default path launches.

The defect this catches cost a whole measurement: `RVE_INT8_EPILOGUE_FOLD` was read into
`Int8Body.fold`, then passed only to `body_prologue_kernel`, which the shipped `RVE_HOP_HALO=1`
never launches. The halo kernel had no `FOLD` parameter at all, so the switch was inert on the
render path while its effect was being discussed from a prologue-kernel measurement.

Everything here is AST over the two source files: no torch, no Triton compilation, no GPU. It
pins the wiring (the signature, the call, the default), not the arithmetic or the timing - those
are a measurement on a GPU and are handed to the supervisor as a LIVE-PROOF WANTED line in the
task's close-out.
"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KERNELS = ROOT / "backend" / "rve_backend" / "pytorch" / "compact" / "int8_kernels.py"
BODY = ROOT / "backend" / "rve_backend" / "pytorch" / "compact" / "int8_body.py"

KERNEL_TREE = ast.parse(KERNELS.read_text(encoding="utf-8"))
BODY_TREE = ast.parse(BODY.read_text(encoding="utf-8"))


def _text(node: ast.AST) -> str:
    return ast.unparse(node)


def _functions(tree: ast.Module) -> dict[str, ast.FunctionDef]:
    return {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}


def _all_args(fn: ast.FunctionDef) -> list[ast.arg]:
    args = fn.args
    return list(getattr(args, "posonlyargs", [])) + list(args.args) + list(args.kwonlyargs)


def _default_of(fn: ast.FunctionDef, name: str) -> ast.AST | None:
    """The default expression of an argument, across positional-only, positional and keyword-only."""
    args = fn.args
    positional = list(getattr(args, "posonlyargs", [])) + list(args.args)
    defaults: list[ast.AST | None] = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    for arg, default in zip(positional, defaults):
        if arg.arg == name:
            return default
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        if arg.arg == name:
            return default
    raise AssertionError(f"{fn.name} has no argument {name}")


def _is_constexpr(arg: ast.arg) -> bool:
    return (_text(arg.annotation) == "tl.constexpr" if arg.annotation is not None else False)


def _constexpr_args(fn: ast.FunctionDef) -> set[str]:
    return {a.arg for a in _all_args(fn) if _is_constexpr(a)}


def _env_gets(tree: ast.Module) -> list[ast.Call]:
    """Every `<something>.environ.get(...)` call (the body also uses the local alias `_os`)."""
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == "get" and isinstance(n.func.value, ast.Attribute)
            and n.func.value.attr == "environ"]


def _env_name(call: ast.Call) -> str | None:
    if call.args and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str):
        return call.args[0].value
    return None


def _is_launch(call: ast.AST, kernel: str) -> bool:
    return (isinstance(call, ast.Call) and isinstance(call.func, ast.Subscript)
            and _text(call.func.value) == kernel)


def _launches(tree: ast.Module, kernel: str) -> list[ast.Call]:
    return [n for n in ast.walk(tree) if _is_launch(n, kernel)]


def _fold_is_read_from_self(call: ast.Call) -> bool:
    return any(k.arg == "FOLD" and _text(k.value) == "self.fold" for k in call.keywords)


def test_fold_is_a_constexpr_with_a_zero_default_on_both_hop_kernels() -> None:
    fns = _functions(KERNEL_TREE)
    for name in ("body_prologue_kernel", "hop_padded_kernel"):
        assert name in fns, f"{name} disappeared from the kernel module"
        assert "FOLD" in _constexpr_args(fns[name]), f"{name} lost its FOLD constexpr"
        default = _default_of(fns[name], "FOLD")
        assert isinstance(default, ast.Constant) and default.value == 0, (
            f"{name}: the fold must stay off by default, got {_text(default)}")
    # constexpr defaults must be last: FOLD goes after WRITE_PADDED, which keeps the existing positional
    # call form valid and makes the signature fail loudly if someone reorders it.
    names = [a.arg for a in fns["hop_padded_kernel"].args.args]
    assert names.index("FOLD") > names.index("WRITE_PADDED")


def test_every_fold_kernel_is_passable_from_the_body() -> None:
    fns = _functions(KERNEL_TREE)
    fold_kernels = {name for name, fn in fns.items() if "FOLD" in _constexpr_args(fn)}
    assert fold_kernels, "no FOLD kernel left: the AST walk would be vacuous"
    for name in fold_kernels:
        calls = _launches(BODY_TREE, name)
        assert calls, f"{name} takes FOLD but the body never launches it"
        for call in calls:
            assert _fold_is_read_from_self(call), (
                f"{name} launch at line {call.lineno} does not pass FOLD=self.fold")


def test_the_default_halo_call_passes_the_knob_it_reads() -> None:
    halo = [n for n in ast.walk(BODY_TREE)
            if isinstance(n, ast.If) and _text(n.test) == "self.hop_halo"]
    assert len(halo) == 1, "expected one `if self.hop_halo:` branch in the body"
    calls = [c for branch in halo for c in ast.walk(branch) if _is_launch(c, "hop_padded_kernel")]
    assert len(calls) == 1, f"the halo branch launches hop_padded_kernel {len(calls)} times"
    assert _fold_is_read_from_self(calls[0]), (
        "the shipped path reads RVE_INT8_EPILOGUE_FOLD but does not pass it to the kernel it launches")


def test_the_epilogue_fold_env_default_is_still_zero() -> None:
    gets = [c for c in _env_gets(BODY_TREE) if _env_name(c) == "RVE_INT8_EPILOGUE_FOLD"]
    assert len(gets) == 1, "RVE_INT8_EPILOGUE_FOLD must be read exactly once in the body"
    get = gets[0]
    assert len(get.args) >= 2 and isinstance(get.args[1], ast.Constant) and get.args[1].value == "0", (
        "the fold is a different-arithmetic change: its env default stays \"0\" until it is measured")
    assignments = [a for a in ast.walk(BODY_TREE) if isinstance(a, ast.Assign)
                   and any(_text(t) == "self.fold" for t in a.targets)
                   and any(node is get for node in ast.walk(a))]
    assert assignments, "the env read no longer feeds self.fold"


def test_other_int8_knobs_are_read_and_reach_a_branch_or_call() -> None:
    """Coarse, deliberately cheap: a knob read into a dead variable must fail this test.

    The second column is a token in the branch test, call argument or assignment target that
    consumes the decision the knob feeds - not a restatement of the env name.
    """
    knobs = (
        ("RVE_HEAD_FUSED", "self.head_fused"),
        ("RVE_TAIL_INT8", "self.tail_int8"),
        ("RVE_TAIL_SHUFFLE", "self.tail_shuffle"),
        ("RVE_TAIL_YUV", "self.out_yuv"),
        ("RVE_TAIL_YUV10", "self.out_yuv10"),
        ("RVE_TAIL_NHWC", "channels_last"),
        ("RVE_HOP_HALO", "self.hop_halo"),
        ("RVE_INT8_GRID_K", "self.grid_k"),
        ("RVE_INT8_PER_CHANNEL", "self.per_tensor"),
    )
    names = {_env_name(c) for c in _env_gets(BODY_TREE)}
    consumers = [_text(n.test) for n in ast.walk(BODY_TREE) if isinstance(n, ast.If)]
    consumers += [_text(k.value) for c in ast.walk(BODY_TREE) if isinstance(c, ast.Call)
                  for k in c.keywords]
    consumers += [_text(t) for a in ast.walk(BODY_TREE) if isinstance(a, ast.Assign) for t in a.targets]
    for name, token in knobs:
        assert name in names, f"{name} is no longer read from the environment"
        assert any(token in text for text in consumers), (
            f"{name} is read but no branch, call or assignment consumes {token!r}")

    # This one is consumed inside the guard that reads it, by rewriting the built bias vectors.
    name = "RVE_INT8_BIAS_CORR"
    assert name in names
    guards = [n for n in ast.walk(BODY_TREE) if isinstance(n, ast.If) and name in _text(n.test)]
    assert guards, "the bias-corr knob is read but its guard disappeared"
    targets = [_text(t) for guard in guards for stmt in guard.body for a in ast.walk(stmt)
               if isinstance(a, ast.Assign) for t in a.targets]
    assert any("['bias']" in target for target in targets), (
        "the bias-corr guard no longer rewrites the hop biases")


def test_tail_yuv10_kernel_is_launched_with_the_matrix_and_gated_by_out_yuv10() -> None:
    """The 10-bit kernel must be wired to the knob that selects it, with the matrix it needs."""
    fns = _functions(KERNEL_TREE)
    assert "tail_int8_yuv10_kernel" in fns
    kernel = fns["tail_int8_yuv10_kernel"]
    constexprs = _constexpr_args(kernel)
    for name in ("KR", "KG", "KB"):
        assert name in constexprs, f"tail_int8_yuv10_kernel lost its {name} constexpr"
    calls = _launches(BODY_TREE, "tail_int8_yuv10_kernel")
    assert len(calls) == 1, f"expected one 10-bit tail launch, found {len(calls)}"
    call = calls[0]
    keywords = {k.arg: _text(k.value) for k in call.keywords if k.arg}
    for name in ("KR", "KG", "KB"):
        assert name in keywords, f"the 10-bit tail launch does not pass {name}"
    # it sits inside the out_yuv10 branch, and certify()/pick_grid_k() turn that flag off
    guards = [n for n in ast.walk(BODY_TREE)
              if isinstance(n, ast.If) and "self.out_yuv10" in _text(n.test)]
    assert guards, "the 10-bit tail has no out_yuv10 branch"
    assert any(call is c for g in guards for c in ast.walk(g)), \
        "the 10-bit tail launch is not inside the out_yuv10 branch"
    for fn_name in ("certify", "pick_grid_k"):
        fn = _functions(BODY_TREE)[fn_name]
        turns_off = False
        for a in ast.walk(fn):
            if not isinstance(a, ast.Assign):
                continue
            targets = []
            for t in a.targets:
                targets.extend(t.elts if isinstance(t, ast.Tuple) else [t])
            values = a.value.elts if isinstance(a.value, ast.Tuple) else [a.value]
            for t, v in zip(targets, values):
                if _text(t) == "self.out_yuv10" and isinstance(v, ast.Constant) and v.value is False:
                    turns_off = True
        assert turns_off, f"{fn_name}() must turn out_yuv10 off to read an RGB tensor"
