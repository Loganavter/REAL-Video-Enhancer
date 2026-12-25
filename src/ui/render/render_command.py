"""The render command line, assembled from the render options and nothing else.

`ProcessTab.build_command` was 185 lines of pure string assembly that happened to live on a widget object, so the only
way to ask "what command does this job produce?" was to build a window. This module is that assembly with the widget
removed (P3 of the seam plan): `ProcessTab.build_command` now calls `build_command` here, and the command list is a
function of its arguments.

Three things are deliberately injected instead of imported:

* **the paths** - the app's interpreters, backend script, model directories, shared-memory names and preview size come
  from `src.constants`, which imports PySide6. `RenderPaths` lets a test state them, and `app_paths()` reads the real
  ones, lazily, for the app. Without that indirection this module could not be exercised on the portable interpreter
  (`tests/test_render_command.py` pins the list against a capture of the pre-move method).
* **the settings** - anything with a `settings` mapping and an `allowedSettings` mapping (the real `Settings` from
  `src/ui/settings/settings_store.py` is one). The command reads fifteen values from it and writes none.
* **the one notice** - UHD mode logs "UHD mode enabled" when it turns on. That is the only side effect the old method
  had besides mutating the options, so it is a callable: the app passes `src.Util.log`, a test passes a list append,
  and the assembly itself touches nothing.

The command must stay byte-identical for a fixed input: it IS the backend's invocation, and a reordered flag is a
different render. Nothing here may add, drop or reorder a flag without a measurement that says why. W3 appends four
service-path flags from `src.app_paths` (`--gpu_profile_path`, `--ffmpeg_log_file`, `--mpv_log_file`,
`--int8_calib_cache`) so the backend writes logs, profiles and calibration caches under the one service root.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass

from ... import app_paths as service_paths
from ...sidecar_paths import report_path_for_output, srcpts_path_for_output

#: Library search path variables PyInstaller rewrites for the frozen bootloader on Linux/AIX; on other platforms it
#: uses DYLD_LIBRARY_PATH/LIBPATH or PATH-style variables, and the documented escape hatch is the matching `_ORIG`.
_FROZEN_LIBRARY_VARS = ("LD_LIBRARY_PATH", "LIBPATH")


def _is_frozen() -> bool:
    """Whether this process is running from a PyInstaller bundle (no Qt/constants import; pure stdlib)."""
    return bool(getattr(sys, "frozen", False)) or bool(getattr(sys, "_MEIPASS", None))


def _bundle_library_roots() -> list[str]:
    """Directories whose library paths a frozen bootloader may prepend (the _MEIPASS dir, or the app dir)."""
    roots: list[str] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(os.path.normpath(os.fspath(meipass)))
    else:
        executable = getattr(sys, "executable", "")
        if executable:
            roots.append(os.path.normpath(os.path.dirname(os.fspath(executable))))
    return roots


def _under_any_root(entry: str, roots: list[str]) -> bool:
    normalized = os.path.normpath(entry)
    for root in roots:
        if normalized == root or normalized.startswith(root + os.sep):
            return True
    return False


def frozen_child_environment(base: Mapping[str, str] | None = None) -> dict[str, str] | None:
    """The environment to hand to an external child process, sanitized for a PyInstaller frozen parent.

    PyInstaller's bootloader prepends its bundled library directory to ``LD_LIBRARY_PATH`` (Linux) / ``LIBPATH``
    and saves the unmodified value in the matching ``_ORIG`` variable.  An external portable Python/backend child
    must not inherit bundled libraries from the frozen app (they can shadow the child's own or the GPU stack's
    libraries), so in a frozen build the original is restored and the marker dropped, or - when no marker exists -
    the bundle directory entries are stripped from the path variable.  Unrelated variables (thread caps, user
    settings) are untouched.

    In a normal (non-frozen) checkout the environment is passed through unchanged: ``None`` for ``base=None`` so a
    caller's ``Popen(env=None)`` keeps inheriting the parent environment, and a shallow copy for an explicit mapping.
    """
    if not _is_frozen():
        return None if base is None else dict(base)

    env = dict(os.environ if base is None else base)
    roots = _bundle_library_roots()
    for variable in _FROZEN_LIBRARY_VARS:
        original_key = f"{variable}_ORIG"
        if original_key in env:
            original = env.pop(original_key)
            if original == "":
                env.pop(variable, None)
            else:
                env[variable] = original
            continue
        if variable not in env:
            continue
        value = env[variable]
        if not value:
            env.pop(variable, None)
            continue
        kept = [
            entry
            for entry in value.split(os.pathsep)
            if entry and not _under_any_root(entry, roots)
        ]
        if kept:
            env[variable] = os.pathsep.join(kept)
        else:
            env.pop(variable, None)
    return env


@dataclass(frozen=True)
class RenderPaths:
    """Everything in the command that is a property of the installation rather than of the job."""

    python: str
    backend_path: str
    cwd: str
    ffmpeg_path: str
    models_path: str
    custom_models_path: str
    paused_shared_memory_id: str
    #: The pane's frame block, its box and the newest-wins seek block. All three are optional on purpose: the app
    #: (`ProcessTab._render_paths`) fills them from the block it allocated, while a caller that models a job without a
    #: pane (the pre-move golden in `test_render_command.py`) leaves them out and gets the command it always had.
    display_state_id: str | None = None
    display_size: str | None = None
    seek_state_id: str | None = None
    #: The announced-box record: the pane asks for a resolution here and the renderer answers with what it fits.
    display_box_id: str | None = None
    #: The render-status block (`/status_state<pid>`): the numbers the pane used to scrape out of stdout.
    #: Optional like the three above, so a caller that models a job with no pane gets the command it always had.
    status_state_id: str | None = None
    #: Optional manifest override: a test/host may point at a manifest outside `cwd` (a frozen bundle keeps it
    #: under `_MEIPASS/runtime/manifest.json` while `cwd` is the installed app root with `runtimes/`).
    runtime_manifest_path: str | None = None
    #: Explicit manifest channel id for the command; `None` resolves the installed channel for the backend.
    runtime_channel: str | None = None


def app_paths() -> RenderPaths:
    """The real installation's paths. Imports `src.constants` here, not at module scope: it needs PySide6."""
    from ...constants import (
        BACKEND_PATH,
        CWD,
        FFMPEG_PATH,
        MODELS_PATH,
        CUSTOM_MODELS_PATH,
        PAUSED_STATE_SHARED_MEMORY_ID,
        PYTHON_EXECUTABLE_PATH,
    )

    return RenderPaths(
        python=PYTHON_EXECUTABLE_PATH,
        backend_path=BACKEND_PATH,
        cwd=CWD,
        ffmpeg_path=FFMPEG_PATH,
        models_path=MODELS_PATH,
        custom_models_path=CUSTOM_MODELS_PATH,
        paused_shared_memory_id=PAUSED_STATE_SHARED_MEMORY_ID,
    )


def _app_notice(message: str) -> None:
    """The app's log line, resolved lazily (`src.Util` is not importable without the app's dependencies)."""
    from ...Util import log

    log(message)


class SettingsWithPending:
    """Read-only view of the Settings store with pending widget edits overlaid for one command.

    The Process page's Encoder Options rows and the Quality Preset row have no visible Apply button of their own:
    the one Apply button lives on the Settings page. A widget edit is the pending value (the store stays untouched
    until Apply/exit), but the job the user starts must run what the controls show - otherwise selecting Fast and
    pressing Start rendered with the stored `best`, silently running fp16. The overlay only copies the mapping; no
    file or store write happens, and every other reader still sees the pending edit as unsaved.
    """

    def __init__(self, settings, changes: dict[str, str]):
        self.settings = {**settings.settings, **changes}
        self.allowedSettings = settings.allowedSettings


def with_pending(settings, changes: dict[str, str] | None):
    """`settings` with `changes` overlaid when there are any; the store itself for an empty harvest."""
    return SettingsWithPending(settings, changes) if changes else settings


def _manifest_path_for(app_root: str | None, explicit: str | None = None) -> str:
    from ...runtime.manifest import resolve_manifest_path

    if explicit:
        return os.fspath(explicit)
    root = app_root or os.getcwd()
    candidate = resolve_manifest_path(root)
    if os.path.isfile(candidate):
        return candidate
    import sys

    if getattr(sys, "_MEIPASS", None):
        fallback = resolve_manifest_path()
        if os.path.isfile(fallback):
            return fallback
    return candidate


def _channel_matches_backend(channel, backend: str) -> bool:
    normalized = str(backend or "").strip().lower()
    if not normalized:
        return False
    if normalized in ("pytorch", "torch"):
        if channel.kind != "pytorch":
            return False
        return any(token == "pytorch" or token.startswith("pytorch (") for token in channel.provides)
    if normalized == "ncnn":
        if channel.kind != "ncnn":
            return False
        return any(
            token == "ncnn" or token.startswith("ncnn (") or token == backend
            for token in channel.provides
        )
    return backend in channel.provides


def _stack_matches_backend(stack, backend: str) -> bool:
    normalized = str(backend or "").strip().lower()
    if not normalized:
        return False
    tokens = [str(token).strip().lower() for token in stack.provides]
    if normalized == "tensorrt":
        return any(token == "tensorrt" or token.startswith("tensorrt-") for token in tokens)
    if normalized in ("tensorrt-rtx", "trt-rtx"):
        return any("rtx" in token or token == normalized for token in tokens)
    return normalized in tokens


def resolve_runtime_channel(backend: str, app_root: str | None = None, *,
                            manifest_path: str | None = None,
                            python_executable: str | None = None) -> str | None:
    """The installed manifest runtime channel id for `backend`, or ``None`` for the legacy command.

    Reads the manifest plus the installed `RuntimeManager` status (markers under `<app_root>/runtimes/` and
    stack overlays under `vendor/`).  Missing manifest, malformed state or no installed channel matching the
    backend returns ``None`` so legacy runs keep the byte-identical command.
    """
    from ...runtime.manifest import ManifestError, load_manifest
    from ...runtime.manager import RuntimeManager

    if not backend or not str(backend).strip():
        return None
    root = app_root or os.getcwd()
    resolved_manifest = _manifest_path_for(app_root, manifest_path)
    if not os.path.isfile(resolved_manifest):
        return None
    try:
        manifest = load_manifest(resolved_manifest)
        if python_executable:
            manager = RuntimeManager(
                app_root=root, manifest=manifest, python_executable=python_executable
            )
        else:
            manager = RuntimeManager(app_root=root, manifest=manifest)
        status = manager.status()
    except (ManifestError, OSError, ValueError, TypeError):
        return None

    matching_channels = []
    for installed in status.installed_channels:
        channel = manifest.channel(installed.id)
        if channel is not None and _channel_matches_backend(channel, backend):
            matching_channels.append(channel)
    if matching_channels:
        matching_channels.sort(key=lambda channel: (-channel.when.priority, channel.id))
        return matching_channels[0].id

    installed_channel_ids = set(status.channel_ids)
    matching_stacks = []
    for installed in status.installed_stacks:
        stack = manifest.stack(installed.id)
        if stack is None or not _stack_matches_backend(stack, backend):
            continue
        if stack.requires_channel not in installed_channel_ids:
            continue
        matching_stacks.append(stack)
    if matching_stacks:
        matching_stacks.sort(key=lambda stack: (-stack.when.priority, stack.id))
        return matching_stacks[0].requires_channel
    return None


def build_command(render_options, settings, is_overwrite: bool = False, paths: RenderPaths | None = None,
                  notice=None, preflight_extra_frames: int = 0, runtime_channel: str | None = None) -> list[str]:
    """The backend invocation for one render job, in the order the backend parses it.

    `render_options` is the tab's `RenderOptions` (nothing is imported from it: the fields are read by name);
    `settings` is the settings store; `is_overwrite` is the tab's answer to "the output file already exists, replace
    it"; `paths` defaults to `app_paths()` and `notice` to `src.Util.log`.

    `runtime_channel` (or `RenderPaths.runtime_channel`) injects an explicit manifest channel id; when left
    out the installed manifest channel for the requested backend is resolved from `paths.cwd`/manifest state.
    Only a resolved/injected channel appends ``--runtime-channel <id>``; without one the command stays
    byte-identical to the legacy layout.

    One mutation is kept from the original, on purpose: the four pytorch collection variants are folded to
    ``"pytorch"`` ON the options object, because the tab's own state and the queue rows read it back afterwards.
    """
    if paths is None:
        paths = app_paths()
    if notice is None:
        notice = _app_notice

    if (
        render_options.backend == "pytorch (cuda)"
        or render_options.backend == "pytorch (rocm)"
        or render_options.backend == "pytorch (xpu)"
        or render_options.backend == "pytorch (mps)"
    ):
        render_options.backend = (
            "pytorch"  # pytorch is the same for both cuda and rocm
        )

    resolved_channel = runtime_channel or paths.runtime_channel
    if isinstance(resolved_channel, str):
        resolved_channel = resolved_channel.strip() or None
    else:
        resolved_channel = None
    if resolved_channel is None:
        resolved_channel = resolve_runtime_channel(
            render_options.backend,
            paths.cwd,
            manifest_path=paths.runtime_manifest_path,
            python_executable=paths.python,
        )

    command = [
        f"{paths.python}",
        "-W",
        "ignore",
        os.path.join(paths.backend_path, "rve-backend.py"),
        "-i",
        render_options.inputFile,
        "-o",
        render_options.outputPath,
        "-b",
        f"{render_options.backend}",
        *(
            ["--runtime-channel", str(resolved_channel)]
            if resolved_channel
            else []
        ),
        "--precision",
        f"{settings.settings['precision']}",
        # the run report + source-PTS sidecar live in the service reports folder, not beside the
        # output (sidecar_paths): the folder the user ships stays clean, and the report is what
        # makes "it got slower" a number with a commit and a card (python3 -m harness.ingest <report>)
        "--report",
        report_path_for_output(render_options.outputPath),
        "--srcpts",
        srcpts_path_for_output(render_options.outputPath),
        "--custom_encoder",
        f" {render_options.encoderCommand} ",
        "--tensorrt_opt_profile",
        f"{settings.settings['tensorrt_optimization_level']}",
        "--pause_shared_memory_id",
        f"{paths.paused_shared_memory_id}",
        # the pane's channel, for EVERY job (a preview just leaves `wanted` at 0): the GUI allocates the block and the
        # backend only ever attaches, so a render started before the window exists still has a block to find
        *(
            [
                "--display_state_id",
                f"{paths.display_state_id}",
                "--display_size",
                f"{paths.display_size}",
                "--seek_state_id",
                f"{paths.seek_state_id}",
                *(["--display_box_id", f"{paths.display_box_id}"] if paths.display_box_id else []),
            ]
            if paths.display_state_id and paths.display_size and paths.seek_state_id
            else []
        ),
        # The status block is a separate segment, so it travels as its own flag: a job that models no pane
        # (the pre-move golden) must still produce the command it always had.
        *(
            ["--status_state_id", f"{paths.status_state_id}"]
            if paths.display_state_id and paths.display_size and paths.seek_state_id
            and paths.status_state_id
            else []
        ),
        "--ncnn_gpu_id",
        f"{settings.settings['ncnn_gpu_id']}",
        "--pytorch_gpu_id",
        f"{settings.settings['pytorch_gpu_id']}",
        "--cwd",
        f"{paths.cwd}",
        "--ffmpeg_path",
        f"{paths.ffmpeg_path}",

    ]

    if render_options.upscaleModelFile:
        modelPath = os.path.join(paths.models_path, render_options.upscaleModelFile)
        if render_options.upscaleModelArch == "custom":
            modelPath = os.path.join(
                paths.custom_models_path, render_options.upscaleModelFile
            )
        command += [
            "--upscale_model",
            modelPath,
        ]
        if render_options.overrideUpscaleScale:
            # None means "the model's own scale is the request": no resize stage, and no flag for the backend to parse.
            command += ["--override_upscale_scale", f"{render_options.overrideUpscaleScale}"]

    if render_options.tilingEnabled:
        command += [
            "--tilesize",
            f"{render_options.tilesize}",
        ]


    if render_options.interpolateModelFile:
        command += [
            "--interpolate_model",
            os.path.join(
                paths.models_path,
                render_options.interpolateModelFile,
            ),
            "--interpolate_factor",
            f"{render_options.interpolateTimes}",
        ]
        if render_options.sloMoMode:
            command += [
                "--slomo_mode",
            ]
        if render_options.dyanmicScaleOpticalFlow:
            command += [
                "--dynamic_scaled_optical_flow",
            ]
        if render_options.ensemble:
            command += [
                "--ensemble",
            ]

    if render_options.deblurModelFile:
        command += [
            "--extra_restoration_models",
            os.path.join(
                paths.models_path,
                render_options.deblurModelFile,
            ),
        ]
    if render_options.denoiseModelFile:
        command += [
            "--extra_restoration_models",
            os.path.join(
                paths.models_path,
                render_options.denoiseModelFile,
            ),
        ]
    if render_options.decompressModelFile:
        command += [
            "--extra_restoration_models",
            os.path.join(
                paths.models_path,
                render_options.decompressModelFile,
            ),
        ]

    if render_options.isPreview:
        # The preview file is read WHILE it is written (the pane tail-follows it): the backend writes a fragmented
        # container with a short GOP for exactly this job, and keeps `+faststart` for real exports.
        command += ["--preview_render"]

    if settings.settings["auto_border_cropping"] == "True":
        command += [
            "--border_detect",
        ]

    if settings.settings["dynamic_tensorrt_engine"] == "True":
        command += [
            "--tensorrt_dynamic_shapes",
        ]

    # The default (auto) is the backend's own default, so it adds no flag and leaves old commands byte-identical.
    # Explicit fast/best carries the user's choice; a stale/unknown value falls back to auto.
    preflight = settings.settings.get("preflight", "auto")
    if preflight not in settings.allowedSettings.get("preflight", ("auto", "fast", "best")):
        preflight = "auto"
    if preflight != "auto":
        command += [
            "--preflight",
            f"{preflight}",
        ]
    # Pending queue rows sharing this engine add their frames to the auto estimate; 0 is the backend default, so an
    # ordinary single job keeps the command byte-identical. Written only when the queue adds shared frames.
    try:
        extra_frames = int(preflight_extra_frames or 0)
    except (TypeError, ValueError):
        extra_frames = 0
    if extra_frames > 0:
        command += [
            "--preflight_extra_frames",
            f"{extra_frames}",
        ]

    # always explicit, even though "best" is the backend default, and tolerant of an
    # older settings.txt that predates the key.
    quality_preset = settings.settings.get("quality_preset", "best")
    if quality_preset not in settings.allowedSettings["quality_preset"]:
        quality_preset = "best"
    command += [
        "--quality_preset",
        f"{quality_preset}",
    ]

    # the backend defaults to reuse ON; the switch is therefore an opt-out, and it is passed explicitly so
    # an old settings.txt cannot silently mean something else than what the selector shows. Off carries no
    # statistic flag at all.
    if settings.settings.get("temporal_reuse", "True") == "False":
        command += ["--no_temporal_reuse"]
    else:
        # The backend/CLI default stays mean_abs, so mean_abs needs no flag either; "auto" and "coarse"
        # ("by cel": compare the drawing, not the film) are passed explicitly.
        statistic = settings.settings.get("temporal_reuse_statistic", "mean_abs")
        if statistic in ("auto", "coarse"):
            command += ["--temporal_reuse_statistic", statistic]

    if settings.settings["scene_change_detection_enabled"] == "False":
        command += ["--scene_detect_method", "none"]
    else:
        command += [
            "--scene_detect_method",
            settings.settings["scene_change_detection_method"],
            "--scene_detect_threshold",
            settings.settings["scene_change_detection_threshold"],
        ]
        if render_options.sceneChangeModelFile:
            command += [
                "--scene_detect_model",
                os.path.join(
                    paths.models_path,
                    render_options.sceneChangeModelFile,
                ),
            ]

    if render_options.benchmarkMode:
        command += ["--benchmark"]

    if settings.settings["uhd_mode"] == "True":
        if render_options.videoWidth > 1920 or render_options.videoHeight > 1080:
            command += ["--UHD_mode"]
            notice("UHD mode enabled")

    if is_overwrite:
        command += ["--overwrite"]

    if render_options.hdrMode:
        command += ["--hdr_mode"]

    # W3 service paths: always resolved here via the one service-path contract, never in the backend.
    # `int8_calib_dir()` returns "" when RVE_INT8_CALIB_CACHE=0/off, which the backend expects as "0";
    # an unset/empty override resolves to `<cache>/int8-calib` before reaching the backend.
    command += [
        "--gpu_profile_path",
        service_paths.gpu_profile_file(),
        "--ffmpeg_log_file",
        service_paths.ffmpeg_log_file(),
        "--mpv_log_file",
        service_paths.mpv_log_file(),
        "--int8_calib_cache",
        service_paths.int8_calib_dir() or "0",
    ]

    return command
