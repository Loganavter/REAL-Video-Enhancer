"""The render command line is a function of the options - pinned byte for byte against the pre-move method.

P3 of the seam plan moved `ProcessTab.build_command` into `src/render/render_command.py`. The risk is not that the move
fails loudly; it is that the order of a flag or one of the fifteen settings it reads drifts while the render still
starts. So the two lists below are a capture of the OLD method's output, taken before the first edit, by executing
the source at commit eb966ae1 (`git show HEAD:src/ui/tabs/ProcessTab.py`, the `build_command` function body) against fixed
options, fixed paths and a fixed settings mapping. They were not produced by the new module - a golden computed by the
code under test proves nothing. One deliberate divergence from that capture: the run report and the source-PTS
sidecar moved to the service reports folder (2026-12-14), so their expected values come from `sidecar_paths` and
the command gained the `--srcpts` flag beside `--report`. W3 appends four service-path flags from `src.app_paths`
(`--gpu_profile_path`, `--ffmpeg_log_file`, `--mpv_log_file`, `--int8_calib_cache`) so the backend never writes
service files beside settings.txt.

No Qt and no display: `RenderOptions` is the real dataclass (`src/render/RenderQueue.py` imports Qt only for typing), the
paths are a `RenderPaths` and the settings are a mapping with the two attributes the builder reads.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# The repo root and `backend/` are on `sys.path` through `tests/conftest.py`; a test that needs
# `src.*` or `backend.rve_backend.*` does not build its own path any more.

from src import app_paths
from src.sidecar_paths import report_path_for_output, srcpts_path_for_output
from src.render.RenderQueue import RenderOptions
from src.runtime.runner import frozen_child_environment
from src.render.render_command import (
    RenderPaths,
    build_command,
    with_pending,
)


PATHS = RenderPaths(
    python="/opt/rve/python/bin/python",
    backend_path="/opt/rve/backend",
    cwd="/opt/rve",
    ffmpeg_path="/opt/rve/bin/ffmpeg",
    models_path="/opt/rve/models",
    custom_models_path="/opt/rve/models/custom",
    paused_shared_memory_id="paused_state_shm",
)

BASE_SETTINGS = {
    "precision": "float16",
    "tensorrt_optimization_level": "3",
    "ncnn_gpu_id": "0",
    "pytorch_gpu_id": "1",
    "auto_border_cropping": "False",
    "dynamic_tensorrt_engine": "False",
    "quality_preset": "best",
    "temporal_reuse": "True",
    "temporal_reuse_statistic": "auto",
    "preview_enabled": "True",
    "scene_change_detection_enabled": "True",
    "scene_change_detection_method": "sudo_scene_detect",
    "scene_change_detection_threshold": "3.5",
    "uhd_mode": "True",
}


class FakeSettings:
    """The two attributes `build_command` reads, and nothing else."""

    def __init__(self, **overrides):
        self.settings = dict(BASE_SETTINGS, **overrides)
        self.allowedSettings = {"quality_preset": ("best", "fast")}


def options(**overrides):
    base = dict(
        inputFile="/in/clip.mkv", outputPath="/out/clip.mkv", videoWidth=1920, videoHeight=1080,
        videoFps=24, tilingEnabled=False, tilesize="256", videoFrameCount=120, backend="ncnn",
        modelScale=2, interpolateTimes=2, benchmarkMode=False, sloMoMode=False,
        dyanmicScaleOpticalFlow=False, ensemble=False,
    )
    base.update(overrides)
    return RenderOptions(**base)


def _service_flags():
    """W3: the four service-path flags appended to every command, resolved at call time."""
    return [
        '--gpu_profile_path', app_paths.gpu_profile_file(),
        '--ffmpeg_log_file', app_paths.ffmpeg_log_file(),
        '--mpv_log_file', app_paths.mpv_log_file(),
        '--int8_calib_cache', app_paths.int8_calib_dir() or '0',
    ]


BACKEND_SCRIPT = os.path.join('/opt/rve/backend', 'rve-backend.py')

MINIMAL = ['/opt/rve/python/bin/python',
 '-W',
 'ignore',
 BACKEND_SCRIPT,
 '-i',
 '/in/clip.mkv',
 '-o',
 '/out/clip.mkv',
 '-b',
 'ncnn',
 '--precision',
 'float16',
 '--report',
 report_path_for_output('/out/clip.mkv'),
 '--srcpts',
 srcpts_path_for_output('/out/clip.mkv'),
 '--custom_encoder',
 ' None ',
 '--tensorrt_opt_profile',
 '3',
 '--pause_shared_memory_id',
 'paused_state_shm',
 '--ncnn_gpu_id',
 '0',
 '--pytorch_gpu_id',
 '1',
 '--cwd',
 '/opt/rve',
 '--ffmpeg_path',
 '/opt/rve/bin/ffmpeg',
 '--quality_preset',
 'best',
 '--temporal_reuse_statistic',
 'auto',
 '--scene_detect_method',
 'sudo_scene_detect',
 '--scene_detect_threshold',
 '3.5'] + _service_flags()

EVERYTHING = ['/opt/rve/python/bin/python',
 '-W',
 'ignore',
 BACKEND_SCRIPT,
 '-i',
 '/in/clip.mkv',
 '-o',
 '/out/clip.mkv',
 '-b',
 'pytorch',
 '--precision',
 'float16',
 '--report',
 report_path_for_output('/out/clip.mkv'),
 '--srcpts',
 srcpts_path_for_output('/out/clip.mkv'),
 '--custom_encoder',
 ' None ',
 '--tensorrt_opt_profile',
 '3',
 '--pause_shared_memory_id',
 'paused_state_shm',
 '--ncnn_gpu_id',
 '0',
 '--pytorch_gpu_id',
 '1',
 '--cwd',
 '/opt/rve',
 '--ffmpeg_path',
 '/opt/rve/bin/ffmpeg',
 '--upscale_model',
 os.path.join('/opt/rve/models/custom', 'upscale.pth'),
 '--override_upscale_scale',
 '2',
 '--tilesize',
 '256',
 '--interpolate_model',
 os.path.join('/opt/rve/models', 'interp.pth'),
 '--interpolate_factor',
 '2',
 '--slomo_mode',
 '--dynamic_scaled_optical_flow',
 '--ensemble',
 '--extra_restoration_models',
 os.path.join('/opt/rve/models', 'deblur.pth'),
 '--extra_restoration_models',
 os.path.join('/opt/rve/models', 'denoise.pth'),
 '--extra_restoration_models',
 os.path.join('/opt/rve/models', 'decompress.pth'),
 '--preview_render',
 '--border_detect',
 '--tensorrt_dynamic_shapes',
 '--quality_preset',
 'best',
 '--no_temporal_reuse',
 '--scene_detect_method',
 'pyscenedetect',
 '--scene_detect_threshold',
 '3.5',
 '--scene_detect_model',
 os.path.join('/opt/rve/models', 'scene.pth'),
 '--benchmark',
 '--UHD_mode',
 '--overwrite',
 '--hdr_mode'] + _service_flags()

SETTINGS_BYTES = ('precision,auto\n'
 'tensorrt_optimization_level,5\n'
 'dynamic_tensorrt_engine,False\n'
 'encoder,libx264\n'
 'video_encoder_speed,medium\n'
 'audio_encoder,copy_audio\n'
 'subtitle_encoder,copy_subtitle\n'
 'audio_bitrate,192k\n'
 'preview_enabled,True\n'
 'scene_change_detection_method,sudo_scene_detect\n'
 'scene_change_detection_enabled,True\n'
 'scene_change_detection_threshold,3.5\n'
 'discord_rich_presence,False\n'
 'video_quality,High\n'
 'output_folder_location,/fixed/Videos\n'
 'last_input_folder_location,/fixed/Videos\n'
 'uhd_mode,True\n'
 'ncnn_gpu_id,0\n'
 'pytorch_gpu_id,0\n'
 'auto_border_cropping,False\n'
 'video_container,mkv\n'
 'video_pixel_format,yuv420p\n'
 'pytorch_version,2.9.0\n'
 'pytorch_backend,CUDA\n'
 'auto_hdr_mode,True\n'
 'quality_preset,best\n'
 'encoder_command,\n'
 'temporal_reuse,True\n'
 'temporal_reuse_statistic,auto\n')


def test_minimal_command_is_byte_identical():
    """The plain ncnn job: no model, no preview, reuse on. This is the list the old method returned."""
    assert build_command(options(), FakeSettings(), paths=PATHS, notice=lambda _m: None) == MINIMAL


def test_every_branch_command_is_byte_identical():
    """Every optional flag on at once: this is what pins the ORDER, not only the presence, of the flags."""
    settings = FakeSettings(
        auto_border_cropping="True", dynamic_tensorrt_engine="True",
        temporal_reuse="False", scene_change_detection_method="pyscenedetect",
    )
    command = build_command(
        options(
            backend="pytorch (cuda)", tilingEnabled=True, benchmarkMode=True, sloMoMode=True,
            dyanmicScaleOpticalFlow=True, ensemble=True, hdrMode=True, isPreview=True,
            upscaleModelFile="upscale.pth", upscaleModelArch="custom", overrideUpscaleScale=2,
            interpolateModelFile="interp.pth", deblurModelFile="deblur.pth",
            denoiseModelFile="denoise.pth", decompressModelFile="decompress.pth",
            sceneChangeModelFile="scene.pth", videoWidth=3840, videoHeight=2160,
        ),
        settings, is_overwrite=True, paths=PATHS, notice=lambda _m: None,
    )
    assert command == EVERYTHING


def test_the_pytorch_variants_are_folded_on_the_options():
    """The one mutation the old method made, kept: the queue row reads the backend back after the command."""
    job = options(backend="pytorch (rocm)")
    build_command(job, FakeSettings(), paths=PATHS, notice=lambda _m: None)
    assert job.backend == "pytorch"


def test_a_custom_upscale_arch_reads_the_custom_model_folder():
    command = build_command(
        options(upscaleModelFile="mine.pth", upscaleModelArch="custom", overrideUpscaleScale=4),
        FakeSettings(), paths=PATHS, notice=lambda _m: None,
    )
    assert command[command.index("--upscale_model") + 1] == os.path.join("/opt/rve/models/custom", "mine.pth")


def test_a_registered_upscale_arch_reads_the_shipped_model_folder():
    command = build_command(
        options(upscaleModelFile="shipped.pth", upscaleModelArch="swinir", overrideUpscaleScale=2),
        FakeSettings(), paths=PATHS, notice=lambda _m: None,
    )
    assert command[command.index("--upscale_model") + 1] == os.path.join("/opt/rve/models", "shipped.pth")


def test_preflight_fast_and_best_add_the_flag():
    for value in ("fast", "best"):
        command = build_command(options(), FakeSettings(preflight=value), paths=PATHS, notice=lambda _m: None)
        assert command[command.index("--preflight") + 1] == value


def test_preflight_auto_is_the_default_and_an_unknown_value_falls_back_to_auto():
    for value in ("auto", "placebo"):
        command = build_command(options(), FakeSettings(preflight=value), paths=PATHS, notice=lambda _m: None)
        assert "--preflight" not in command


def test_preflight_extra_frames_is_omitted_by_default_and_added_when_queued_rows_share_the_engine():
    plain = build_command(options(), FakeSettings(), paths=PATHS, notice=lambda _m: None)
    assert "--preflight_extra_frames" not in plain

    shared = build_command(options(), FakeSettings(), paths=PATHS, notice=lambda _m: None,
                           preflight_extra_frames=720)
    assert shared[shared.index("--preflight_extra_frames") + 1] == "720"


def test_an_unknown_quality_preset_falls_back_to_best():
    """An old settings.txt can hold a value the current build no longer offers; the backend must still get one."""
    command = build_command(options(), FakeSettings(quality_preset="turbo"), paths=PATHS, notice=lambda _m: None)
    assert command[command.index("--quality_preset") + 1] == "best"


def test_pending_quality_preset_overlays_the_store_for_the_command_without_writing_it():
    """Selecting Fast on the Process page is pending until Apply/exit, but the started job must run Fast."""
    stored = FakeSettings(quality_preset="best")

    command = build_command(options(), with_pending(stored, {"quality_preset": "fast"}),
                            paths=PATHS, notice=lambda _m: None)

    assert command[command.index("--quality_preset") + 1] == "fast"
    assert stored.settings["quality_preset"] == "best", "building a command must not harvest the pending edit"
    plain = build_command(options(), with_pending(stored, {}), paths=PATHS, notice=lambda _m: None)
    assert plain[plain.index("--quality_preset") + 1] == "best"


def test_scene_detection_off_is_one_flag_and_no_threshold():
    command = build_command(
        options(), FakeSettings(scene_change_detection_enabled="False"), paths=PATHS, notice=lambda _m: None
    )
    assert command[command.index("--scene_detect_method") + 1] == "none"
    assert "--scene_detect_threshold" not in command


def test_coarse_reuse_is_passed_only_when_chosen():
    coarse = build_command(
        options(), FakeSettings(temporal_reuse="True", temporal_reuse_statistic="coarse"),
        paths=PATHS, notice=lambda _m: None,
    )
    assert coarse[coarse.index("--temporal_reuse_statistic") + 1] == "coarse"
    mean_abs = build_command(
        options(), FakeSettings(temporal_reuse="True", temporal_reuse_statistic="mean_abs"),
        paths=PATHS, notice=lambda _m: None,
    )
    assert "--temporal_reuse_statistic" not in mean_abs


@pytest.mark.parametrize("pair,expected", [
    (("False", "mean_abs"), ["--no_temporal_reuse"]),
    (("True", "mean_abs"), []),
    (("True", "coarse"), ["--temporal_reuse_statistic", "coarse"]),
    (("True", "auto"), ["--temporal_reuse_statistic", "auto"]),
])
def test_four_selector_states_produce_exact_command_bytes(pair, expected):
    """Off carries no statistic flag; mean_abs is the backend default; coarse/auto pass their statistic."""
    command = build_command(
        options(), FakeSettings(temporal_reuse=pair[0], temporal_reuse_statistic=pair[1]),
        paths=PATHS, notice=lambda _m: None,
    )
    stat = MINIMAL.index("--temporal_reuse_statistic")
    base = MINIMAL[:stat] + MINIMAL[stat + 2:]
    tail = base.index("--scene_detect_method")
    assert command == base[:tail] + expected + base[tail:]


def test_uhd_mode_is_noticed_exactly_once_and_only_over_1080p():
    """The old method logged "UHD mode enabled" from inside the assembly; the notice is injected now."""
    notices = []
    build_command(options(videoWidth=3840), FakeSettings(), paths=PATHS, notice=notices.append)
    assert notices == ["UHD mode enabled"]

    notices.clear()
    build_command(options(videoWidth=1920), FakeSettings(), paths=PATHS, notice=notices.append)
    assert notices == []


# --- manifest runtime channel commands (contract change #3: new golden rows, legacy rows identical) -----

CHANNEL_MINIMAL = ['/opt/rve/python/bin/python',
 '-W',
 'ignore',
 BACKEND_SCRIPT,
 '-i',
 '/in/clip.mkv',
 '-o',
 '/out/clip.mkv',
 '-b',
 'ncnn',
 '--runtime-channel',
 'ncnn',
 '--precision',
 'float16',
 '--report',
 report_path_for_output('/out/clip.mkv'),
 '--srcpts',
 srcpts_path_for_output('/out/clip.mkv'),
 '--custom_encoder',
 ' None ',
 '--tensorrt_opt_profile',
 '3',
 '--pause_shared_memory_id',
 'paused_state_shm',
 '--ncnn_gpu_id',
 '0',
 '--pytorch_gpu_id',
 '1',
 '--cwd',
 '/opt/rve',
 '--ffmpeg_path',
 '/opt/rve/bin/ffmpeg',
 '--quality_preset',
 'best',
 '--temporal_reuse_statistic',
 'auto',
 '--scene_detect_method',
 'sudo_scene_detect',
 '--scene_detect_threshold',
 '3.5'] + _service_flags()


def _runtime_when(**overrides):
    data = {
        "platforms": ["linux"],
        "arches": ["x86_64"],
        "python": "3.12",
        "gpu_vendors": ["nvidia"],
        "priority": 10,
    }
    data.update(overrides)
    return data


def _runtime_lock_text(pins):
    import hashlib

    lines = ["# fixture lock", "# source-distributions: none", ""]
    packages = []
    for pin in sorted(pins):
        name, version = pin.split("==", 1)
        canonical = name.replace("_", "-").lower()
        sha = hashlib.sha256(f"{canonical}=={version}".encode("utf-8")).hexdigest()
        lines.append(f"{canonical}=={version} --hash=sha256:{sha}")
        packages.append({"name": canonical, "version": version, "sha256": sha})
    return "\n".join(lines) + "\n", sorted(packages, key=lambda item: item["name"])


def _write_runtime_app(root, *, install_channels=(), install_stacks=(), manifest_python="3.12.9"):
    """Create a minimal valid manifest/locks/runtime markers tree for render command tests."""
    import hashlib
    import json

    import platform
    from src.runtime.manifest import normalize_arch, normalize_platform

    app = Path(root)
    target = (
        f"{normalize_platform(sys.platform)}-{normalize_arch(platform.machine())}-"
        f"py{int(manifest_python.split('.')[0])}{int(manifest_python.split('.')[1])}"
    )
    channels = [
        {
            "id": "pytorch-cuda",
            "kind": "pytorch",
            "label": "PyTorch CUDA",
            "provides": ["pytorch (cuda)"],
            "when": _runtime_when(priority=20),
            "pins": ["torch==2.9.0+cu130"],
            "index_urls": ["https://example.test/simple"],
            "locks": {target: f"runtime/locks/pytorch-cuda/{target}.txt"},
            "verified_size_bytes": 1000,
            "no_deps": True,
        },
        {
            "id": "ncnn",
            "kind": "ncnn",
            "label": "NCNN",
            "provides": ["ncnn"],
            "when": _runtime_when(priority=10, gpu_vendors=[]),
            "pins": ["ncnn==1.0.20250916"],
            "index_urls": ["https://example.test/simple"],
            "locks": {target: f"runtime/locks/ncnn/{target}.txt"},
            "verified_size_bytes": 1000,
            "no_deps": True,
        },
    ]
    stacks = [
        {
            "id": "trt-standard",
            "label": "TensorRT standard",
            "requires_channel": "pytorch-cuda",
            "install_dir": "vendor/trt-standard-2.15.0",
            "provides": ["tensorrt"],
            "when": _runtime_when(priority=20),
            "pins": ["overlay==1.0.0"],
            "index_urls": ["https://example.test/simple"],
            "locks": {target: f"runtime/locks/trt-standard/{target}.txt"},
            "no_deps": True,
            "verified_size_bytes": 1000,
        },
    ]
    data = {
        "schema": 1,
        "python": manifest_python,
        "channels": channels,
        "stacks": stacks,
        "legacy_cleanup": ["tensorrt"],
    }
    packages_by_id = {}
    for entry in [*channels, *stacks]:
        text, packages = _runtime_lock_text(entry["pins"])
        relative = entry["locks"][target]
        full = app / relative
        full.parent.mkdir(parents=True, exist_ok=True)
        # Write exact bytes: text-mode write on Windows turns LF into CRLF, which would make the marker's
        # lock_sha256 (computed over the LF text) disagree with the lock file on disk.
        full.write_bytes(text.encode("utf-8"))
        packages_by_id[entry["id"]] = (relative, hashlib.sha256(text.encode("utf-8")).hexdigest(), packages)
    manifest_path = app / "runtime" / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    from src.runtime.manifest import load_manifest, manifest_digest

    manifest = load_manifest(str(manifest_path))
    digest = manifest_digest(manifest)
    for channel_id in install_channels:
        entry = manifest.channel(channel_id)
        assert entry is not None
        lock_path, lock_sha, packages = packages_by_id[channel_id]
        marker = {
            "schema": 1,
            "kind": "channel",
            "id": channel_id,
            "manifest_digest": digest,
            "lock_target": target,
            "lock_path": lock_path,
            "lock_sha256": lock_sha,
            "packages": packages,
            "installed_at": "2026-12-22T00:00:00+00:00",
            "source_distributions": [],
            "verified": True,
        }
        root_dir = app / "runtimes" / channel_id
        root_dir.mkdir(parents=True, exist_ok=True)
        (root_dir / "runtime.json").write_text(json.dumps(marker, indent=2), encoding="utf-8")
    for stack_id in install_stacks:
        entry = manifest.stack(stack_id)
        assert entry is not None
        lock_path, lock_sha, packages = packages_by_id[stack_id]
        marker = {
            "schema": 1,
            "kind": "stack",
            "id": stack_id,
            "manifest_digest": digest,
            "lock_target": target,
            "lock_path": lock_path,
            "lock_sha256": lock_sha,
            "packages": packages,
            "installed_at": "2026-12-22T00:00:00+00:00",
            "source_distributions": [],
            "verified": True,
            "requires_channel": entry.requires_channel,
            "install_dir": entry.install_dir,
        }
        root_dir = app / entry.install_dir
        root_dir.mkdir(parents=True, exist_ok=True)
        (root_dir / "runtime.json").write_text(json.dumps(marker, indent=2), encoding="utf-8")
    return manifest


def _paths_at(root, **overrides):
    from dataclasses import replace

    values = {"cwd": str(root), "runtime_manifest_path": None, "runtime_channel": None}
    values.update(overrides)
    return replace(PATHS, **values)


def _legacy_minimal_at(root):
    """MINIMAL with only the injected `--cwd` path replaced (everything else byte-identical)."""
    return [str(root) if item == "/opt/rve" else item for item in MINIMAL]


def test_channel_command_matches_new_golden_and_legacy_rows_stay_identical(tmp_path):
    explicit_kwarg = build_command(
        options(), FakeSettings(), paths=PATHS, notice=lambda _m: None, runtime_channel="ncnn"
    )
    assert explicit_kwarg == CHANNEL_MINIMAL
    assert explicit_kwarg != MINIMAL

    explicit_paths = build_command(
        options(), FakeSettings(), paths=_paths_at("/opt/rve", runtime_channel="ncnn"),
        notice=lambda _m: None,
    )
    assert explicit_paths == CHANNEL_MINIMAL

    # Manifest present but no installed root -> legacy byte-identical command (no flag).
    app = tmp_path / "app"
    _write_runtime_app(app)
    legacy = build_command(
        options(), FakeSettings(), paths=_paths_at(app), notice=lambda _m: None
    )
    assert legacy == _legacy_minimal_at(app)
    assert "--runtime-channel" not in legacy


def test_channel_is_selected_by_backend_from_installed_markers(tmp_path):
    app = tmp_path / "app"
    _write_runtime_app(app, install_channels=("pytorch-cuda", "ncnn"))

    pytorch_command = build_command(
        options(backend="pytorch (cuda)"),
        FakeSettings(),
        paths=_paths_at(app),
        notice=lambda _m: None,
    )
    flag = pytorch_command.index("--runtime-channel")
    assert pytorch_command[flag + 1] == "pytorch-cuda"
    assert pytorch_command[flag - 2:flag] == ["-b", "pytorch"]
    assert pytorch_command.count("--runtime-channel") == 1

    ncnn_command = build_command(
        options(backend="ncnn"), FakeSettings(), paths=_paths_at(app), notice=lambda _m: None
    )
    assert ncnn_command[ncnn_command.index("--runtime-channel") + 1] == "ncnn"
    assert ncnn_command.count("--runtime-channel") == 1


def test_tensorrt_backend_resolves_required_channel_only_with_installed_stack(tmp_path):
    app_with_stack = tmp_path / "with_stack"
    _write_runtime_app(
        app_with_stack, install_channels=("pytorch-cuda",), install_stacks=("trt-standard",)
    )
    command = build_command(
        options(backend="tensorrt"),
        FakeSettings(),
        paths=_paths_at(app_with_stack),
        notice=lambda _m: None,
    )
    assert command[command.index("--runtime-channel") + 1] == "pytorch-cuda"
    assert command.count("--runtime-channel") == 1

    app_without_stack = tmp_path / "without_stack"
    _write_runtime_app(app_without_stack, install_channels=("pytorch-cuda",))
    legacy = build_command(
        options(backend="tensorrt"),
        FakeSettings(),
        paths=_paths_at(app_without_stack),
        notice=lambda _m: None,
    )
    assert "--runtime-channel" not in legacy


def test_installed_marker_is_required_and_corrupt_marker_falls_back_to_legacy(tmp_path):
    app = tmp_path / "app"
    _write_runtime_app(app, install_channels=("ncnn",))
    marker = app / "runtimes" / "ncnn" / "runtime.json"
    marker.write_text("{not valid json", encoding="utf-8")
    command = build_command(
        options(backend="ncnn"), FakeSettings(), paths=_paths_at(app), notice=lambda _m: None
    )
    assert command == _legacy_minimal_at(app)


def test_runtime_manifest_path_injection_and_meipass_layout(tmp_path, monkeypatch):
    import shutil
    import sys

    app = tmp_path / "app"
    _write_runtime_app(app, install_channels=("ncnn",))
    explicit = build_command(
        options(backend="ncnn"),
        FakeSettings(),
        paths=_paths_at(app, runtime_manifest_path=str(app / "runtime" / "manifest.json")),
        notice=lambda _m: None,
    )
    assert explicit[explicit.index("--runtime-channel") + 1] == "ncnn"

    # Frozen layout: manifest/locks under _MEIPASS/runtime while runtimes live next to the executable.
    meipass = tmp_path / "meipass"
    meipass.mkdir()
    shutil.move(str(app / "runtime"), str(meipass / "runtime"))
    monkeypatch.setattr(sys, "_MEIPASS", str(meipass), raising=False)
    frozen = build_command(
        options(backend="ncnn"), FakeSettings(), paths=_paths_at(app), notice=lambda _m: None
    )
    assert frozen[frozen.index("--runtime-channel") + 1] == "ncnn"


def _clear_frozen(monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)


def _set_frozen(monkeypatch, meipass="/opt/rve/_internal"):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", meipass, raising=False)


def test_frozen_child_environment_is_unchanged_outside_a_frozen_build(monkeypatch):
    _clear_frozen(monkeypatch)
    assert frozen_child_environment() is None
    base = {"LD_LIBRARY_PATH": "/usr/lib:/opt/lib", "KEEP": "yes"}
    copied = frozen_child_environment(base)
    assert copied == base
    assert copied is not base, "an explicit mapping must be copied, never mutated or shared"


def test_frozen_child_environment_restores_original_library_path_and_drops_marker(monkeypatch):
    _set_frozen(monkeypatch)
    env = frozen_child_environment({
        "LD_LIBRARY_PATH": "/opt/rve/_internal:/usr/lib",
        "LD_LIBRARY_PATH_ORIG": "/usr/local/lib",
        "OMP_NUM_THREADS": "4",
        "KEEP": "yes",
    })
    assert env["LD_LIBRARY_PATH"] == "/usr/local/lib"
    assert "LD_LIBRARY_PATH_ORIG" not in env
    assert env["OMP_NUM_THREADS"] == "4"
    assert env["KEEP"] == "yes"


def test_frozen_child_environment_empty_original_deletes_library_path(monkeypatch):
    _set_frozen(monkeypatch)
    env = frozen_child_environment({
        "LD_LIBRARY_PATH": "/opt/rve/_internal",
        "LD_LIBRARY_PATH_ORIG": "",
        "KEEP": "yes",
    })
    assert "LD_LIBRARY_PATH" not in env
    assert "LD_LIBRARY_PATH_ORIG" not in env
    assert env["KEEP"] == "yes"


def test_frozen_child_environment_without_orig_strips_bundle_entries(monkeypatch):
    _set_frozen(monkeypatch)
    env = frozen_child_environment({
        "LD_LIBRARY_PATH": os.pathsep.join([
            "/usr/lib", "/opt/rve/_internal", "/opt/rve/_internal/lib", "/opt/local/lib"]),
        "KEEP": "yes",
    })
    assert env["LD_LIBRARY_PATH"] == os.pathsep.join(["/usr/lib", "/opt/local/lib"])
    only_bundle = frozen_child_environment({"LD_LIBRARY_PATH": "/opt/rve/_internal"})
    assert "LD_LIBRARY_PATH" not in only_bundle


def test_frozen_child_environment_covers_libpath_orig_and_bundle_stripping(monkeypatch):
    _set_frozen(monkeypatch)
    restored = frozen_child_environment({
        "LIBPATH": os.pathsep.join(["/opt/rve/_internal", "/usr/lib"]),
        "LIBPATH_ORIG": "/usr/original/lib",
    })
    assert restored["LIBPATH"] == "/usr/original/lib"
    assert "LIBPATH_ORIG" not in restored

    stripped = frozen_child_environment(
        {"LIBPATH": os.pathsep.join(["/opt/rve/_internal", "/usr/lib"])})
    assert stripped["LIBPATH"] == "/usr/lib"


def test_explicit_runtime_channel_wins_without_duplicating_the_flag(tmp_path):
    app = tmp_path / "app"
    _write_runtime_app(app, install_channels=("pytorch-cuda", "ncnn"))
    command = build_command(
        options(backend="pytorch"),
        FakeSettings(),
        paths=_paths_at(app, runtime_channel="ncnn"),
        notice=lambda _m: None,
        runtime_channel="pytorch-cuda",
    )
    assert command.count("--runtime-channel") == 1
    assert command[command.index("--runtime-channel") + 1] == "pytorch-cuda"
