"""Offline tests for the startup measurement runner (no backend, torch, Qt or GPU)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER_PATH = REPO_ROOT / "src" / "devtools" / "measure_backend_startup.py"
_spec = importlib.util.spec_from_file_location("measure_backend_startup", RUNNER_PATH)
runner = importlib.util.module_from_spec(_spec)
sys.modules["measure_backend_startup"] = runner
assert _spec.loader is not None
_spec.loader.exec_module(runner)

EXPECTED_SCENARIO_IDS = {
    "trt-rtx-cache-span",
    "trt-standard-cache-span",
    "trt-rtx-cache-multi",
    "trt-rtx-cold-span",
    "trt-standard-cold-span",
    "trt-rtx-cache-restoration",
    "pytorch-cuda-span",
    "pytorch-cuda-multi",
    "pytorch-cuda-restoration",
    "pytorch-cuda-fast-int8",
    "trt-rtx-cache-tile-reuse",
    "ncnn-vulkan-span",
    "ncnn-vulkan-interp",
    "trt-rtx-cache-raw-span",
}

ARTIFACT_FIELDS = {
    "schema_version", "runner_version", "scenario", "arm", "round", "order_index",
    "session_id", "commit", "commit_dirty", "platform", "python_executable",
    "python_version", "cwd", "argv", "input_path", "model_paths", "output_path",
    "cache_state_expected", "spawn_to_first_frame_s", "process_start_to_first_frame_s",
    "backend_init_ms", "phases", "first_frame_seen", "timed_out",
    "terminated_by_runner", "exit_code", "engine_build_s", "engine_load_s",
    "cold_build_observed", "importtime_top", "forbidden_imports", "required_imports",
    "missing_required_marks",
}


def _args(**overrides) -> argparse.Namespace:
    values = dict(
        python=sys.executable,
        repo_root=str(REPO_ROOT),
        cwd=str(REPO_ROOT),
        ffmpeg_path=None,
        input="source.mkv",
        output="out.mkv",
        upscale_model="upscale.pth",
        restoration_model=[],
        interp_model=None,
        session_id="sess-test",
        scenario="trt-rtx-cache-span",
        arm="base",
        round=1,
        order_index=0,
        extra_arg=[],
        tile_reuse_mode=None,
        tile_reuse_size=None,
        quality_preset=None,
        precision=None,
        out=None,
        force=False,
        timeout=None,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def _invoke(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(RUNNER_PATH), *argv],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=60,
    )


def _common_cli() -> list[str]:
    return [
        "--repo-root", str(REPO_ROOT),
        "--input", "source.mkv",
        "--output", "out.mkv",
        "--upscale-model", "upscale.pth",
    ]


# --- parser ---------------------------------------------------------------------------------------

def test_phase_regex_with_backend_prefix_and_quoted_model_names():
    lines = [
        "BACKEND: phase: video probe 12 ms",
        "BACKEND: phase: model load upscale 'my model (2x).pth' 145 ms",
        "phase: model load restoration 'restore_v2.pth' 55 ms",
        "phase: model load interpolation 'rife47.pth' 300 ms",
        "phase: model wrapper 17 ms",
        "BACKEND: phase: trt runtime import 821 ms",
        "phase: trt preflight 31 ms",
        "phase: engine load 2400 ms",
        "phase: reader open 4 ms",
        "phase: writer/encoder init 90 ms",
        "phase: backend init 3500 ms",
        "phase: failed: RuntimeError: no engine",
        "BACKEND: phase: failed: ValueError: bad shape",
        "Using backend: tensorrt",
    ]
    parsed = runner.parse_stream(lines, t0=0.0)
    names = [p["name"] for p in parsed["phases"]]
    assert names == [
        "video probe", "model load upscale", "model load restoration",
        "model load interpolation", "model wrapper", "trt runtime import",
        "trt preflight", "engine load", "reader open", "writer/encoder init",
        "backend init",
    ]
    assert parsed["phases"][1]["ms"] == 145.0
    assert len(parsed["events"]) == 2
    assert all(e["kind"] == "phase_failed" for e in parsed["events"])
    assert "phase: failed: RuntimeError: no engine" in parsed["events"][0]["raw"]


def test_parse_stream_keeps_duplicate_phases_and_startup_marker():
    lines = [
        "BACKEND: phase: engine load 100 ms",
        "BACKEND: startup: first frame enqueued 3.42 s after process start",
        "BACKEND: phase: engine load 12 ms",
        "BACKEND: TensorRT engine built in 12.50 seconds (x, flavor rtx).",
        "BACKEND: TensorRT engine loaded in 0.13 seconds (x, flavor rtx).",
    ]
    parsed = runner.parse_stream(lines, t0=0.0)
    assert [p["name"] for p in parsed["phases"]] == ["engine load", "engine load"]
    assert parsed["phases"][0]["ms"] == 100.0
    assert parsed["phases"][1]["ms"] == 12.0
    assert parsed["startup_marker"]["uptime"] == 3.42
    assert parsed["engine_build_s"] == [12.5]
    assert parsed["engine_load_s"] == [0.13]


def test_parse_phase_line_rejects_failure_events():
    assert runner.parse_phase_line("BACKEND: phase: failed: RuntimeError: boom") is None
    assert runner.parse_phase_line("TensorRT engine built in 1.2 seconds") is None


# --- scenario table and CLI ----------------------------------------------------------------------

def test_scenario_table_ids_exact_set_and_contracts():
    assert set(runner.SCENARIOS) == EXPECTED_SCENARIO_IDS
    for name, scenario in runner.SCENARIOS.items():
        assert scenario.cache_state_expected in {"hit", "cold", "n/a"}, name
        assert scenario.roles <= {"upscale", "restoration", "interp"}, name
        assert scenario.flags, name
        assert scenario.backend in {"tensorrt", "pytorch", "ncnn"}, name
    tile = runner.SCENARIOS["trt-rtx-cache-tile-reuse"]
    assert "--tile_reuse_mode on" in tile.flags
    assert "--tile_reuse_size 512" in tile.flags
    assert runner.SCENARIOS["trt-rtx-cache-raw-span"].env["RVE_RAW_TRT"] == "1"
    assert "interp" in runner.SCENARIOS["ncnn-vulkan-interp"].roles
    assert runner.SCENARIOS["pytorch-cuda-restoration"].roles == frozenset({"restoration"})
    assert "fast" in " ".join(runner.SCENARIOS["pytorch-cuda-fast-int8"].flags)


def test_list_scenarios_json_prints_full_table():
    proc = _invoke("--list-scenarios", "--json")
    assert proc.returncode == 0, proc.stderr
    table = json.loads(proc.stdout)
    assert set(table) == EXPECTED_SCENARIO_IDS
    assert set(table["trt-rtx-cache-span"]) == {
        "backend", "flags", "roles", "cache_state_expected",
        "forbidden_imports", "required_imports", "required_marks", "env",
    }
    assert table["trt-rtx-cache-span"]["cache_state_expected"] == "hit"
    assert table["trt-rtx-cold-span"]["cache_state_expected"] == "cold"


def test_plan_is_deterministic_balanced_and_launches_nothing(tmp_path):
    cli = [
        "plan", * _common_cli(),
        "--scenario", "trt-rtx-cache-span", "--rounds", "4",
        "--session-id", "s1", "--json",
    ]
    first = _invoke(*cli)
    second = _invoke(*cli)
    assert first.returncode == 0 and second.returncode == 0, first.stderr
    assert first.stdout == second.stdout
    rows = json.loads(first.stdout)
    assert len(rows) == 12
    assert [r["order_index"] for r in rows] == list(range(12))
    assert [r["round"] for r in rows] == [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]
    assert [r["arm"] for r in rows[:3]] == ["base", "candidate", "aa"]
    assert [r["arm"] for r in rows[3:6]] == ["candidate", "base", "aa"]
    assert all(r["scenario"] == "trt-rtx-cache-span" for r in rows)
    assert all(r["session_id"] == "s1" for r in rows)
    assert not list(tmp_path.iterdir())
    assert "out" not in first.stdout


def test_plan_rejects_fewer_than_three_rounds():
    proc = _invoke("plan", *_common_cli(), "--scenario", "trt-rtx-cache-span", "--rounds", "2")
    assert proc.returncode != 0


def test_missing_required_role_exits_2(tmp_path):
    proc = _invoke(
        "run", "--repo-root", str(REPO_ROOT),
        "--input", "source.mkv", "--output", "out.mkv",
        "--scenario", "trt-rtx-cache-restoration",
        "--out", str(tmp_path / "missing.json"),
    )
    assert proc.returncode == 2
    assert "restoration" in proc.stderr
    assert not (tmp_path / "missing.json").exists()


def test_missing_interp_role_exits_2(tmp_path):
    proc = _invoke(
        "run", *_common_cli(),
        "--scenario", "trt-rtx-cache-multi",
        "--out", str(tmp_path / "missing.json"),
    )
    assert proc.returncode == 2
    assert "interp" in proc.stderr


# --- fake child execution ------------------------------------------------------------------------

_FAKE_CHILD = textwrap.dedent("""
    import sys
    for line in [
        "BACKEND: phase: video probe 3 ms",
        "BACKEND: phase: model wrapper 11 ms",
        "BACKEND: phase: trt runtime import 420 ms",
        "BACKEND: phase: trt preflight 22 ms",
        "BACKEND: phase: engine load 1100 ms",
        "phase: failed: RuntimeError: harmless test event",
        "BACKEND: TensorRT engine loaded in 1.10 seconds (x, flavor rtx).",
        "BACKEND: phase: backend init 1600 ms",
        "import time:       420 |       420 |   json.decoder",
        "import time:      3100 |      420000 | tensorrt_rtx",
        "import time:      4200 |      420000 | torch_tensorrt",
        "import time:      2000 |      200000 | tensorrt",
        "BACKEND: startup: first frame enqueued 2.10 s after process start",
    ]:
        print(line, flush=True)
    # stay alive so the runner must terminate the process group
    import time
    while True:
        time.sleep(0.2)
""")


def _fake_popen_factory(script: str, calls: list[dict]):
    def factory(argv, **kwargs):
        calls.append({"argv": argv, "kwargs": kwargs})
        return subprocess.Popen(
            [sys.executable, "-u", "-c", script],
            stdout=kwargs.get("stdout"),
            stderr=kwargs.get("stderr"),
            encoding=kwargs.get("encoding"),
            errors=kwargs.get("errors"),
            bufsize=kwargs.get("bufsize", 1),
            start_new_session=kwargs.get("start_new_session", False),
            env=kwargs.get("env"),
            cwd=kwargs.get("cwd"),
        )
    return factory


def test_run_writes_full_schema_artifact_and_cleans_up(tmp_path):
    script = tmp_path / "child.py"
    script.write_text(_FAKE_CHILD, encoding="utf-8")
    calls: list[dict] = []
    out = tmp_path / "artifact.json"
    args = _args(
        scenario="trt-rtx-cache-span",
        out=str(out),
        arm="candidate",
        round=2,
        order_index=5,
        input=str(tmp_path / "source.mkv"),
        output=str(tmp_path / "out.mkv"),
        upscale_model=str(tmp_path / "upscale.pth"),
    )
    (tmp_path / "upscale.pth").write_bytes(b"fake-model-weights")
    artifact = runner.run_scenario(
        args, popen_factory=_fake_popen_factory(script.read_text(encoding="utf-8"), calls),
    )
    assert out.exists()
    assert json.loads(out.read_text(encoding="utf-8")) == artifact
    assert ARTIFACT_FIELDS <= set(artifact)
    assert artifact["schema_version"] == 1
    assert artifact["scenario"] == "trt-rtx-cache-span"
    assert artifact["arm"] == "candidate" and artifact["round"] == 2
    assert artifact["order_index"] == 5 and artifact["session_id"] == "sess-test"
    assert artifact["first_frame_seen"] is True
    assert artifact["timed_out"] is False
    assert artifact["terminated_by_runner"] is True
    assert artifact["spawn_to_first_frame_s"] is not None
    assert artifact["process_start_to_first_frame_s"] == 2.10
    assert artifact["backend_init_ms"] == 1600.0
    assert [p["name"] for p in artifact["phases"]] == [
        "video probe", "model wrapper", "trt runtime import", "trt preflight",
        "engine load", "backend init",
    ]
    assert all("t" in p and "raw" in p and "ms" in p for p in artifact["phases"])
    assert len(artifact["events"]) == 1
    assert artifact["engine_load_s"] == [1.10]
    assert artifact["cold_build_observed"] is False
    assert artifact["missing_required_marks"] == []
    assert artifact["importtime_top"] == [
        {"module": "tensorrt_rtx", "cumulative_us": 420000, "self_us": 3100},
        {"module": "torch_tensorrt", "cumulative_us": 420000, "self_us": 4200},
        {"module": "tensorrt", "cumulative_us": 200000, "self_us": 2000},
        {"module": "json.decoder", "cumulative_us": 420, "self_us": 420},
    ]
    assert artifact["required_imports"] == ["tensorrt_rtx"]
    assert artifact["forbidden_imports"] == []
    assert artifact["model_paths"]["upscale"]["sha256"]
    assert artifact["model_paths"]["upscale"]["size"] == len(b"fake-model-weights")
    assert artifact["cache_state_expected"] == "hit"
    assert "-u" in calls[0]["argv"]
    assert "-X" in calls[0]["argv"] and "importtime" in calls[0]["argv"]
    env = calls[0]["kwargs"]["env"]
    assert env["PYTHONUNBUFFERED"] == "1"
    assert env["PYTHONUTF8"] == "1"
    assert env["PYTHONIOENCODING"] == "utf-8"
    assert calls[0]["kwargs"]["stderr"] is subprocess.STDOUT
    assert calls[0]["kwargs"]["encoding"] == "utf-8"
    assert calls[0]["kwargs"]["errors"] == "replace"
    if os.name != "nt":
        assert calls[0]["kwargs"]["start_new_session"] is True


def test_run_captures_a_final_line_without_a_trailing_newline(tmp_path):
    script = tmp_path / "partial.py"
    script.write_text(
        "import sys\n"
        "sys.stdout.write('BACKEND: phase: video probe 7 ms')\n"
        "sys.stdout.flush()\n",
        encoding="utf-8",
    )
    out = tmp_path / "partial.json"
    args = _args(out=str(out), scenario="trt-rtx-cache-span")
    artifact = runner.run_scenario(
        args,
        popen_factory=_fake_popen_factory(script.read_text(encoding="utf-8"), []),
        timeout_s=10,
    )
    assert artifact["timed_out"] is False
    assert artifact["first_frame_seen"] is False
    assert artifact["terminated_by_runner"] is False
    assert [p["name"] for p in artifact["phases"]] == ["video probe"]
    assert artifact["phases"][0]["ms"] == 7.0


def test_run_refuses_overwrite_unless_force(tmp_path):
    script = tmp_path / "child.py"
    script.write_text(_FAKE_CHILD, encoding="utf-8")
    out = tmp_path / "artifact.json"
    out.write_text("{}", encoding="utf-8")
    args = _args(out=str(out), scenario="trt-rtx-cache-span")
    factory = _fake_popen_factory(_FAKE_CHILD, [])
    with pytest.raises(FileExistsError):
        runner.run_scenario(args, popen_factory=factory)
    assert out.read_text(encoding="utf-8") == "{}"
    args.force = True
    runner.run_scenario(args, popen_factory=factory)
    assert json.loads(out.read_text(encoding="utf-8"))["schema_version"] == 1


def test_run_timeout_kills_tree_and_records_marker_absent(tmp_path):
    hang = tmp_path / "hang.py"
    hang.write_text("import time\nprint('phase: video probe 1 ms', flush=True)\nwhile True: time.sleep(0.2)\n",
                    encoding="utf-8")
    out = tmp_path / "timeout.json"
    args = _args(out=str(out), scenario="trt-rtx-cache-span")
    killed = []
    def kill_pg(pgid, sig):
        killed.append((pgid, sig))
        os.killpg(pgid, sig)
    artifact = runner.run_scenario(
        args,
        popen_factory=_fake_popen_factory(hang.read_text(encoding="utf-8"), []),
        kill_pg=kill_pg,
        timeout_s=0.35,
    )
    assert artifact["timed_out"] is True
    assert artifact["first_frame_seen"] is False
    assert artifact["spawn_to_first_frame_s"] is None
    if os.name != "nt":
        assert killed and killed[0][1] == signal.SIGTERM


@pytest.mark.skipif(os.name == "nt", reason="POSIX process group semantics")
def test_process_group_cleanup_uses_sigterm_then_sigkill_if_needed(tmp_path):
    # A fake proc that ignores SIGTERM on the first killpg call and dies on SIGKILL.
    class _FakeProc:
        pid = 424242
        returncode = -9
        stdout = None
        def __init__(self):
            self.terms = 0
        def poll(self):
            return self.returncode if self.terms >= 2 else None
        def wait(self, timeout=None):
            if self.terms < 2:
                raise subprocess.TimeoutExpired([], timeout)
            return self.returncode
        def kill(self):
            self.terms = 2

    proc = _FakeProc()
    calls = []
    def kill_pg(pgid, sig):
        calls.append((pgid, sig))
        proc.terms += 1
    runner.kill_tree(proc, kill_pg=kill_pg)
    assert calls == [(424242, signal.SIGTERM), (424242, signal.SIGKILL)]
    assert proc.poll() == -9


def test_scenario_options_appear_in_child_argv(tmp_path):
    script = tmp_path / "child.py"
    script.write_text(_FAKE_CHILD, encoding="utf-8")
    calls: list[dict] = []
    args = _args(
        out=str(tmp_path / "a.json"),
        scenario="trt-rtx-cache-tile-reuse",
        tile_reuse_mode="on",
        tile_reuse_size="512",
        quality_preset="fast",
        precision="float16",
        ffmpeg_path="ffmpeg-bin",
    )
    runner.run_scenario(args, popen_factory=_fake_popen_factory(script.read_text(encoding="utf-8"), calls))
    argv = calls[0]["argv"]
    assert "--ffmpeg_path" in argv and "ffmpeg-bin" in argv
    assert "--tile_reuse_mode" in argv and "on" in argv
    assert "--tile_reuse_size" in argv and "512" in argv
    assert "--quality_preset" in argv and "fast" in argv
    assert "--precision" in argv and "float16" in argv


def test_import_contract_is_computed_from_importtime_names():
    scenario = runner.SCENARIOS["trt-standard-cache-span"]
    importtime = [
        {"module": "torch_tensorrt._C", "cumulative_us": 400000, "self_us": 900},
        {"module": "cupy.cuda", "cumulative_us": 120000, "self_us": 300},
    ]
    top, forbidden, required = runner.compute_import_contract(scenario, importtime)
    assert required == ["torch_tensorrt"]
    assert forbidden == []
    assert top[0]["cumulative_us"] >= top[1]["cumulative_us"]
    top, forbidden, required = runner.compute_import_contract(
        runner.SCENARIOS["trt-rtx-cache-span"],
        [{"module": "tensorrt_rtx", "cumulative_us": 200000, "self_us": 100},
         {"module": "cupy", "cumulative_us": 10000, "self_us": 50}],
    )
    assert required == ["tensorrt_rtx"]
    assert forbidden == []


def test_arrival_timestamps_preserve_monotonic_order_from_spawn():
    lines = [
        (0.012, "BACKEND: phase: video probe 3 ms\n"),
        (0.140, "BACKEND: phase: model wrapper 11 ms\n"),
        (1.250, "BACKEND: startup: first frame enqueued 2.10 s after process start\n"),
    ]
    parsed = runner.parse_stream(lines, t0=100.0)
    assert [p["t"] for p in parsed["phases"]] == [0.012, 0.14]
    assert parsed["phases"][0]["t"] < parsed["phases"][1]["t"] < parsed["startup_marker"]["t"]


def test_restoration_only_scenario_does_not_pass_or_require_upscale_model():
    scenario = runner.SCENARIOS["pytorch-cuda-restoration"]
    assert runner.missing_roles(scenario, _args(upscale_model=None, restoration_model=["r.pth"])) == []
    args = _args(
        scenario="pytorch-cuda-restoration",
        upscale_model=None,
        restoration_model=["r.pth"],
    )
    argv = runner.build_argv("pytorch-cuda-restoration", args, REPO_ROOT)
    assert "--upscale_model" not in argv
    assert "--extra_restoration_models" in argv and "r.pth" in argv
