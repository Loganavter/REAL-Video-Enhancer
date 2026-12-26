"""Measure backend startup phases across the baseline matrix scenarios.

This is a pure-stdlib runner for the supervisor. It spawns one backend process per
arm/scenario/round, captures its phase and startup marks from a merged output stream,
terminates the process once the first frame is enqueued, and writes one JSON artifact.

It deliberately imports neither torch nor Qt; host paths, model roles and process
executables come only from CLI arguments or the environment.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import signal
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RUNNER_VERSION = "1"
SCHEMA_VERSION = 1

#: Ordered phase names this runner knows about (existing marks plus the W0 additive marks).
KNOWN_PHASES = (
    "video probe",
    "model wrapper",
    "trt runtime import",
    "trt preflight",
    "engine load",
    "model load upscale",
    "model load restoration",
    "model load interpolation",
    "reader open",
    "writer/encoder init",
    "backend init",
)
W0_PHASES = ("model wrapper", "trt runtime import", "trt preflight", "engine load")

_PHASE_RE = re.compile(
    r"^(?:BACKEND:\s+)?phase:\s+(?P<name>[a-z][a-z0-9 /_-]*?)"
    r"(?:\s+'[^']*')?\s+(?P<ms>\d+(?:\.\d+)?)\s+ms\b"
)
_STARTUP_RE = re.compile(
    r"^(?:BACKEND:\s+)?startup:\s*first frame enqueued\s+(?P<uptime>[\d.]+)\s+s"
)
_FAILED_RE = re.compile(r"^(?:BACKEND:\s+)?phase:\s+failed:")
_ENGINE_BUILT_RE = re.compile(
    r"TensorRT engine built in\s+(?P<s>\d+(?:\.\d+)?)\s+seconds"
)
_ENGINE_LOADED_RE = re.compile(
    r"TensorRT engine loaded in\s+(?P<s>\d+(?:\.\d+)?)\s+seconds"
)
_IMPORTTIME_RE = re.compile(
    r"^import time:\s*(?P<self_us>\d+)\s*\|\s*(?P<cumulative_us>\d+)\s*\|\s*(?P<module>\S+)\s*$"
)


@dataclass(frozen=True)
class Scenario:
    """One row of the immutable scenario table."""

    backend: str
    flags: tuple[str, ...]
    roles: frozenset[str]
    cache_state_expected: str
    forbidden_imports: frozenset[str] = frozenset()
    required_imports: frozenset[str] = frozenset()
    required_marks: tuple[str, ...] = ()
    env: Mapping[str, str] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "flags": list(self.flags),
            "roles": sorted(self.roles),
            "cache_state_expected": self.cache_state_expected,
            "forbidden_imports": sorted(self.forbidden_imports),
            "required_imports": sorted(self.required_imports),
            "required_marks": list(self.required_marks),
            "env": dict(self.env),
        }


# Required model roles: upscale, restoration, interp. A scenario declares the roles it
# needs so a missing --restoration-model or --interp-model fails before a child is spawned.
_TRT_CORE = frozenset({"torch_tensorrt", "tensorrt"})
_TRT_RTX = frozenset({"tensorrt_rtx"})
_TRT_STD = frozenset({"torch_tensorrt"})
_NCNN = frozenset({"ncnn", "upscale_ncnn_py", "rife_ncnn_vulkan_python"})
_PYTORCH = frozenset({"torch"})

SCENARIOS: Mapping[str, Scenario] = {
    "trt-rtx-cache-span": Scenario(
        backend="tensorrt",
        flags=("--backend tensorrt", "--preflight auto"),
        roles=frozenset({"upscale"}),
        cache_state_expected="hit",
        required_imports=_TRT_RTX,
        required_marks=W0_PHASES,
    ),
    "trt-standard-cache-span": Scenario(
        backend="tensorrt",
        flags=("--backend tensorrt", "--preflight best"),
        roles=frozenset({"upscale"}),
        cache_state_expected="hit",
        required_imports=_TRT_STD,
        required_marks=W0_PHASES,
    ),
    "trt-rtx-cache-multi": Scenario(
        backend="tensorrt",
        flags=("--backend tensorrt", "--preflight auto", "--interpolate_factor 2"),
        roles=frozenset({"upscale", "interp"}),
        cache_state_expected="hit",
        required_imports=_TRT_RTX,
        required_marks=W0_PHASES,
    ),
    "trt-rtx-cold-span": Scenario(
        backend="tensorrt",
        flags=("--backend tensorrt", "--preflight auto"),
        roles=frozenset({"upscale"}),
        cache_state_expected="cold",
        required_imports=_TRT_RTX,
        required_marks=W0_PHASES,
    ),
    "trt-standard-cold-span": Scenario(
        backend="tensorrt",
        flags=("--backend tensorrt", "--preflight best"),
        roles=frozenset({"upscale"}),
        cache_state_expected="cold",
        required_imports=_TRT_STD,
        required_marks=W0_PHASES,
    ),
    "trt-rtx-cache-restoration": Scenario(
        backend="tensorrt",
        flags=("--backend tensorrt", "--preflight auto"),
        roles=frozenset({"upscale", "restoration"}),
        cache_state_expected="hit",
        required_imports=_TRT_RTX,
        required_marks=W0_PHASES,
    ),
    "pytorch-cuda-span": Scenario(
        backend="pytorch",
        flags=("--backend pytorch",),
        roles=frozenset({"upscale"}),
        cache_state_expected="n/a",
        required_imports=_PYTORCH,
        required_marks=("model wrapper",),
    ),
    "pytorch-cuda-multi": Scenario(
        backend="pytorch",
        flags=("--backend pytorch", "--interpolate_factor 2"),
        roles=frozenset({"upscale", "interp"}),
        cache_state_expected="n/a",
        required_imports=_PYTORCH,
        required_marks=("model wrapper",),
    ),
    "pytorch-cuda-restoration": Scenario(
        backend="pytorch",
        flags=("--backend pytorch",),
        roles=frozenset({"restoration"}),
        cache_state_expected="n/a",
        required_imports=_PYTORCH,
    ),
    "pytorch-cuda-fast-int8": Scenario(
        backend="pytorch",
        flags=("--backend pytorch", "--quality_preset fast", "--int8_fit int8"),
        roles=frozenset({"upscale"}),
        cache_state_expected="n/a",
        required_imports=_PYTORCH,
        required_marks=("model wrapper",),
    ),
    "trt-rtx-cache-tile-reuse": Scenario(
        backend="tensorrt",
        flags=(
            "--backend tensorrt",
            "--preflight auto",
            "--tile_reuse_mode on",
            "--tile_reuse_size 512",
        ),
        roles=frozenset({"upscale"}),
        cache_state_expected="hit",
        required_imports=_TRT_RTX,
        required_marks=W0_PHASES,
    ),
    "ncnn-vulkan-span": Scenario(
        backend="ncnn",
        flags=("--backend ncnn",),
        roles=frozenset({"upscale"}),
        cache_state_expected="n/a",
        required_imports=_NCNN,
    ),
    "ncnn-vulkan-interp": Scenario(
        backend="ncnn",
        flags=("--backend ncnn", "--interpolate_factor 2"),
        roles=frozenset({"upscale", "interp"}),
        cache_state_expected="n/a",
        required_imports=_NCNN,
    ),
    "trt-rtx-cache-raw-span": Scenario(
        backend="tensorrt",
        flags=("--backend tensorrt", "--preflight auto"),
        roles=frozenset({"upscale"}),
        cache_state_expected="hit",
        env={"RVE_RAW_TRT": "1"},
        required_imports=_TRT_CORE,
        required_marks=W0_PHASES,
    ),
}

_ARMS = ("base", "candidate", "aa")


def parse_phase_line(line: str) -> dict[str, Any] | None:
    """Parse one duration mark, or return None for non-marks and failure events."""
    if _FAILED_RE.match(line):
        return None
    match = _PHASE_RE.match(line.strip())
    if match is None:
        return None
    return {"name": match.group("name").strip(), "ms": float(match.group("ms"))}


def parse_stream(lines: list[Any], t0: float) -> dict[str, Any]:
    """Parse a merged child output stream with monotonic timestamps from spawn.

    ``lines`` are in arrival order, either plain strings or ``(arrival_t, line)`` pairs
    where ``arrival_t`` is monotonic seconds from spawn recorded in the read loop;
    ``t0`` is the ``time.monotonic()`` value recorded just before the child was spawned.
    Duplicates are preserved (hotReload calls _load again), ``phase: failed:`` lines
    become events instead of duration marks.
    """
    phases: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    importtime_top: list[dict[str, Any]] = []
    startup_marker: dict[str, Any] | None = None
    engine_build_s: list[float] = []
    engine_load_s: list[float] = []
    for entry in lines:
        if isinstance(entry, tuple):
            t, raw = entry[0], entry[1]
            t = round(float(t), 6)
        else:
            raw = entry
            t = round(time.monotonic() - t0, 6)
        line = raw.rstrip("\r\n")
        if _FAILED_RE.match(line.strip()):
            events.append({"kind": "phase_failed", "t": t, "raw": line})
            continue
        parsed = parse_phase_line(line)
        if parsed is not None:
            phases.append({
                "name": parsed["name"],
                "ms": parsed["ms"],
                "t": t,
                "raw": line,
            })
            continue
        startup = _STARTUP_RE.match(line.strip())
        if startup is not None and startup_marker is None:
            startup_marker = {
                "uptime": float(startup.group("uptime")),
                "t": t,
                "raw": line,
            }
            continue
        built = _ENGINE_BUILT_RE.search(line)
        if built is not None:
            engine_build_s.append(float(built.group("s")))
        loaded = _ENGINE_LOADED_RE.search(line)
        if loaded is not None:
            engine_load_s.append(float(loaded.group("s")))
        imp = _IMPORTTIME_RE.match(line.rstrip())
        if imp is not None:
            importtime_top.append({
                "module": imp.group("module"),
                "cumulative_us": int(imp.group("cumulative_us")),
                "self_us": int(imp.group("self_us")),
            })
    return {
        "phases": phases,
        "events": events,
        "startup_marker": startup_marker,
        "engine_build_s": engine_build_s,
        "engine_load_s": engine_load_s,
        "importtime_top": importtime_top,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_fingerprint(path: str | None) -> dict[str, Any] | None:
    """Basename, size, mtime_ns and sha256 for one model path (no absolute path literals)."""
    if not path:
        return None
    file_path = Path(path)
    if not file_path.is_file():
        return {"basename": file_path.name, "size": None, "mtime_ns": None, "sha256": None}
    stat = file_path.stat()
    return {
        "basename": file_path.name,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": _sha256(file_path),
    }


def scenario_flags(
    scenario: Scenario,
    args: argparse.Namespace,
) -> list[str]:
    """Expand one scenario's flag template with host values from CLI args."""
    replacements = {
        "{input}": args.input,
        "{output}": args.output,
        "{ffmpeg_path}": args.ffmpeg_path,
        "{upscale_model}": args.upscale_model,
        "{interp_model}": args.interp_model,
        "{restoration_model}": args.restoration_model[0] if args.restoration_model else None,
    }
    expanded: list[str] = []
    upscale_model = args.upscale_model if "upscale" in scenario.roles else None
    for flag, value in (
        ("--input", args.input),
        ("--output", args.output),
        ("--ffmpeg_path", args.ffmpeg_path),
        ("--upscale_model", upscale_model),
    ):
        if value is not None:
            expanded.extend([flag, str(value)])
    for template in scenario.flags:
        flag = template
        for key, value in replacements.items():
            if key in flag:
                flag = flag.replace(key, "" if value is None else str(value))
        expanded.extend(flag.split())
    if args.interp_model:
        expanded.extend(["--interpolate_model", str(args.interp_model)])
    for model in args.restoration_model or ():
        expanded.extend(["--extra_restoration_models", str(model)])
    overrides = (
        ("--tile_reuse_mode", getattr(args, "tile_reuse_mode", None)),
        ("--tile_reuse_size", getattr(args, "tile_reuse_size", None)),
        ("--quality_preset", getattr(args, "quality_preset", None)),
        ("--precision", getattr(args, "precision", None)),
    )
    for flag, value in overrides:
        if value is not None:
            expanded.extend([flag, str(value)])
    for token in args.extra_arg or ():
        expanded.extend(token.split())
    return [item for item in expanded if item != ""]


def missing_roles(scenario: Scenario, args: argparse.Namespace) -> list[str]:
    """Model roles required by the scenario that the supplied CLI args do not cover."""
    missing = []
    if "upscale" in scenario.roles and not args.upscale_model:
        missing.append("upscale")
    if "restoration" in scenario.roles and not args.restoration_model:
        missing.append("restoration")
    if "interp" in scenario.roles and not args.interp_model:
        missing.append("interp")
    return missing


def _git_commit(repo_root: Path) -> tuple[str, bool]:
    """Best-effort commit hash and dirty flag; never fails the run."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root),
            text=True, stderr=subprocess.DEVNULL, timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        commit = "unknown"
    try:
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(repo_root),
            text=True, stderr=subprocess.DEVNULL, timeout=10,
        ).strip())
    except (OSError, subprocess.SubprocessError):
        dirty = False
    return commit, dirty


def build_argv(
    scenario_name: str,
    args: argparse.Namespace,
    repo_root: Path,
) -> list[str]:
    """Full child argv: python -u <backend entrypoint> <expanded flags>."""
    scenario = SCENARIOS[scenario_name]
    entry = repo_root / "backend" / "rve-backend.py"
    return [args.python, "-u", "-X", "importtime", str(entry), *scenario_flags(scenario, args)]


def build_plan(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Deterministic balanced A/B/AA run list; launches nothing and applies no thresholds."""
    rounds = int(args.rounds)
    if rounds < 3:
        raise ValueError("plan requires >= 3 rounds")
    scenario = args.scenario
    rows: list[dict[str, Any]] = []
    order_index = 0
    for round_no in range(1, rounds + 1):
        arms = ("base", "candidate", "aa") if round_no % 2 else ("candidate", "base", "aa")
        for arm in arms:
            rows.append({
                "order_index": order_index,
                "round": round_no,
                "arm": arm,
                "scenario": scenario,
                "session_id": args.session_id,
            })
            order_index += 1
    return rows


def kill_tree(proc: subprocess.Popen, kill_pg: Any = None) -> None:
    """Terminate a child and its whole process tree, escalating to SIGKILL.

    POSIX uses the child's session process group; Windows uses taskkill /T /F.
    ``kill_pg`` is injectable so the POSIX cleanup path is testable without a real
    process group.
    """
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
        return
    killpg = kill_pg or os.killpg
    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        pgid = proc.pid
    try:
        killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        try:
            killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            proc.kill()
        proc.wait(timeout=2)


def compute_import_contract(
    scenario: Scenario,
    importtime_top: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Compute forbidden/required imports from observed `import time:` package roots.

    Only the packages the child actually imported (roots of the module names emitted by
    `-X importtime`) are matched against the scenario contract; no host environment is
    hardcoded. ``importtime_top`` is ordered by cumulative microseconds descending.
    """
    top = sorted(importtime_top, key=lambda item: -item["cumulative_us"])[:20]
    observed_roots = {item["module"].split(".")[0] for item in importtime_top}
    forbidden = sorted(observed_roots & set(scenario.forbidden_imports))
    required = sorted(observed_roots & set(scenario.required_imports))
    return top, forbidden, required


def compute_missing_marks(
    scenario: Scenario,
    phases: list[dict[str, Any]],
) -> list[str]:
    present = {phase["name"] for phase in phases}
    return [name for name in scenario.required_marks if name not in present]


def run_scenario(
    args: argparse.Namespace,
    *,
    kill_pg: Any = None,
    timeout_s: float | None = None,
    popen_factory: Any = None,
) -> dict[str, Any]:
    """Spawn one child, parse its merged output, clean up its tree and build the artifact."""
    scenario_name = args.scenario
    scenario = SCENARIOS[scenario_name]
    missing = missing_roles(scenario, args)
    if missing:
        raise ValueError("missing required model roles: " + ", ".join(missing))
    out_path = Path(args.out)
    if out_path.exists() and not args.force:
        raise FileExistsError(f"artifact exists (use --force): {out_path}")

    repo_root = Path(args.repo_root).resolve()
    cwd = Path(args.cwd).resolve() if args.cwd else repo_root
    argv = build_argv(scenario_name, args, repo_root)
    env = dict(os.environ)
    env.update({
        "PYTHONUNBUFFERED": "1",
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
    })
    env.update(scenario.env)

    popen = popen_factory or subprocess.Popen
    runner_kwargs: dict[str, Any] = {
        "cwd": str(cwd),
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "encoding": "utf-8",
        "errors": "replace",
        "bufsize": 1,
    }
    if os.name != "nt":
        runner_kwargs["start_new_session"] = True

    lines: list[tuple[float, str]] = []
    t0 = time.monotonic()
    startup_t: float | None = None
    timed_out = False
    terminated_by_runner = False
    proc = popen(argv, **runner_kwargs)
    try:
        deadline = None if timeout_s is None else t0 + timeout_s
        stream = proc.stdout
        assert stream is not None
        import codecs
        import selectors

        def _consume(parts: list[str]) -> None:
            nonlocal startup_t
            for line in parts:
                arrived = round(time.monotonic() - t0, 6)
                lines.append((arrived, line))
                if startup_t is None and _STARTUP_RE.match(line.strip()):
                    startup_t = time.monotonic()
                    break

        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        selector = selectors.DefaultSelector()
        selector.register(stream.fileno(), selectors.EVENT_READ)
        pending = ""
        eof = False
        try:
            while True:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    timed_out = True
                    break
                ready = selector.select(timeout=min(0.05, remaining) if remaining is not None else 0.05)
                if not ready:
                    if proc.poll() is not None:
                        # Drain anything still buffered before EOF.
                        try:
                            chunk = os.read(stream.fileno(), 65536)
                        except OSError:
                            chunk = b""
                        if chunk:
                            pending += decoder.decode(chunk)
                            parts = pending.splitlines(keepends=True)
                            pending = parts.pop() if parts and not parts[-1].endswith(("\n", "\r")) else ""
                            _consume(parts)
                        eof = True
                        if startup_t is not None:
                            break
                        continue
                    continue
                try:
                    chunk = os.read(stream.fileno(), 65536)
                except OSError:
                    chunk = b""
                if not chunk:
                    eof = True
                    if proc.poll() is not None:
                        break
                    continue
                pending += decoder.decode(chunk)
                parts = pending.splitlines(keepends=True)
                if parts and not parts[-1].endswith(("\n", "\r")):
                    pending = parts.pop()
                else:
                    pending = ""
                _consume(parts)
                if startup_t is not None:
                    break
                if eof and proc.poll() is not None and not pending:
                    break
        finally:
            selector.close()
        if pending and startup_t is None:
            lines.append((round(time.monotonic() - t0, 6), pending + decoder.decode(b"", final=True)))
        if startup_t is not None:
            terminated_by_runner = True
            kill_tree(proc, kill_pg=kill_pg)
        elif timed_out:
            kill_tree(proc, kill_pg=kill_pg)
        else:
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                terminated_by_runner = True
                kill_tree(proc, kill_pg=kill_pg)
    finally:
        if proc.poll() is None:
            kill_tree(proc, kill_pg=kill_pg)
        if proc.stdout is not None:
            proc.stdout.close()

    parsed = parse_stream(lines, t0)
    marker = parsed["startup_marker"]
    first_frame_seen = marker is not None
    spawn_to_first_frame = (
        round(startup_t - t0, 6) if startup_t is not None else None
    )
    process_start_to_first_frame = marker["uptime"] if marker else None
    backend_init_ms = next(
        (phase["ms"] for phase in parsed["phases"] if phase["name"] == "backend init"),
        None,
    )
    importtime_top, forbidden, required = compute_import_contract(
        scenario, parsed["importtime_top"]
    )
    commit, dirty = _git_commit(repo_root)
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "runner_version": RUNNER_VERSION,
        "scenario": scenario_name,
        "arm": args.arm,
        "round": args.round,
        "order_index": args.order_index,
        "session_id": args.session_id,
        "commit": commit,
        "commit_dirty": dirty,
        "platform": platform.platform(),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "cwd": str(cwd),
        "argv": argv,
        "input_path": args.input,
        "model_paths": {
            "upscale": model_fingerprint(
                args.upscale_model if "upscale" in scenario.roles else None
            ),
            "restoration": [model_fingerprint(m) for m in (args.restoration_model or ())],
            "interp": model_fingerprint(
                args.interp_model if "interp" in scenario.roles else None
            ),
        },
        "output_path": args.output,
        "cache_state_expected": scenario.cache_state_expected,
        "spawn_to_first_frame_s": spawn_to_first_frame,
        "process_start_to_first_frame_s": process_start_to_first_frame,
        "backend_init_ms": backend_init_ms,
        "phases": parsed["phases"],
        "events": parsed["events"],
        "first_frame_seen": first_frame_seen,
        "timed_out": timed_out,
        "terminated_by_runner": terminated_by_runner,
        "exit_code": proc.returncode,
        "engine_build_s": parsed["engine_build_s"],
        "engine_load_s": parsed["engine_load_s"],
        "cold_build_observed": bool(parsed["engine_build_s"]),
        "importtime_top": importtime_top,
        "forbidden_imports": forbidden,
        "required_imports": required,
        "missing_required_marks": compute_missing_marks(scenario, parsed["phases"]),
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return artifact


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--cwd", default=None)
    parser.add_argument("--ffmpeg-path", default=None)
    parser.add_argument("--input", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--upscale-model", default=None)
    parser.add_argument("--restoration-model", action="append", default=[])
    parser.add_argument("--interp-model", default=None)
    parser.add_argument("--session-id", default="")
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), required=True)
    parser.add_argument("--arm", choices=_ARMS, default="base")
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--order-index", type=int, default=0)
    parser.add_argument("--extra-arg", action="append", default=[])
    parser.add_argument("--tile-reuse-mode", choices=("off", "auto", "on"), default=None)
    parser.add_argument("--tile-reuse-size", type=int, default=None)
    parser.add_argument("--quality-preset", choices=("best", "fast"), default=None)
    parser.add_argument("--precision", choices=("auto", "float16", "float32"), default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-scenarios", action="store_true")
    parser.add_argument("--json", action="store_true")
    sub = parser.add_subparsers(dest="command")

    plan = sub.add_parser("plan", help="print a deterministic A/B/AA run list")
    _add_common_args(plan)
    plan.add_argument("--rounds", type=int, default=3)
    plan.add_argument("--json", action="store_true")

    run = sub.add_parser("run", help="spawn one child and write one JSON artifact")
    _add_common_args(run)
    run.add_argument("--out", required=True)
    run.add_argument("--force", action="store_true")
    run.add_argument("--timeout", type=float, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_scenarios:
        table = {name: SCENARIOS[name].as_dict() for name in sorted(SCENARIOS)}
        if args.json:
            print(json.dumps(table, indent=2, sort_keys=True))
        else:
            for name, row in table.items():
                print(f"{name}: backend={row['backend']} roles={','.join(row['roles'])} "
                      f"cache={row['cache_state_expected']}")
        return 0
    if args.command == "plan":
        try:
            rows = build_plan(args)
        except ValueError as error:
            parser.error(str(error))
        if args.json:
            print(json.dumps(rows, indent=2, sort_keys=True))
        else:
            for row in rows:
                print(f"{row['order_index']:03d} round={row['round']} "
                      f"arm={row['arm']} scenario={row['scenario']}")
        return 0
    if args.command == "run":
        try:
            run_scenario(args, timeout_s=args.timeout)
        except (ValueError, FileExistsError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
