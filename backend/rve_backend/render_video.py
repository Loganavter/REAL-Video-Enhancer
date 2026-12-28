import time as _time
from threading import Thread, current_thread

# Process-relative clock: the wall-clock "Time to complete render" starts in the writer
# thread, so it hides everything before it (interpreter/import, engine build or deserialize,
# ffmpeg + NVENC init) and the flush at the end. On a 94-frame clip that fixed part is
# ~1.5 s, i.e. 16 ms/frame - large enough to be misread as per-frame overhead.
#
# ONE zero for every "since process start" line: `utils.Util.process_uptime()`. This module used to keep its own `_T0`,
# set AFTER the torch/tensorrt imports, so `startup:` and `phase: backend init` were seconds from different origins under
# one label and could not be subtracted (startup: could read SMALLER than phase:). Util is the first backend module the
# entry point imports, so its mark is the closest honest "the process exists" a phase line can use (telemetry audit
# 2026-11-27, 5.10). A line that says "since process start" now means the same thing everywhere.

import os
import queue
import math
from collections.abc import Mapping
from time import sleep
from time import perf_counter as _perf_counter, time
from typing import Optional
import sys
from multiprocessing import shared_memory
import cv2

from .io.ffmpeg_read import FFmpegRead
from .io.ffmpeg_write import FFmpegWrite, ensure_pipe_output_frame, resolve_pipe_pixel_format
from .io.mpv_output import MPVOutput
from .ffmpeg import InformationWriteOut
from .utils.encoders import EncoderSettings
from .utils.scene_detect import SceneDetect
from .utils.util import log, resize_frame_bytes, guard_render_thread, process_uptime
from .utils.LogPolicy import JobPhases, ProgressLimiter, LEVEL_DEBUG
from .pytorch.gpu_profile import DEFAULT_FILENAME as GPU_PROFILE_FILENAME
from .pytorch.preflight import normalize_mode as normalize_preflight
from .utils.FpsSeries import fps_series, next_sample_frame, sample_stride
from .utils.border_detect import BorderDetect, cache_location
from .utils.video_info import OpenCVInfo
from .utils.DisplayChannel import (
    ETA_UNSET,
    PHASE_BUILDING_ENGINE,
    PHASE_DONE,
    PHASE_FAILED,
    PHASE_FINALISING,
    PHASE_PREPARING,
    PHASE_RENDERING,
    StatusChannel,
    engine_code,
)
import numpy as np


class _LazyTorch:
    """Resolve torch on first attribute access so importing this module needs no torch."""

    def __getattr__(self, name):
        import torch as _torch
        return getattr(_torch, name)


torch = _LazyTorch()


def _staged_picture(staged):
    """Split a stager's `take()` answer into `(result, original, fmt, width, height, time_s, index)`.

    The stager hands ONE payload: the result, and - when `has_original` - the original right after it. The
    channel takes them as two arguments because it writes the slot itself (result first), and only the caller
    knows the geometry to split at. `original` is None when the slot holds one picture.

    A five-field answer is read as a single picture: a stager (or a test stub) that predates the pair.
    """
    payload, fmt, width, height, stamp = staged[:5]
    width, height = int(width), int(height)
    has_original = bool(staged[5]) if len(staged) > 5 else False
    index = staged[6] if len(staged) > 6 else None
    original = None
    if has_original:
        split = width * height * 3
        if len(payload) >= 2 * split:
            original = payload[split:2 * split]
            payload = payload[:split]
        else:
            # A half that is not there is no original: the result alone still reaches the pane.
            index = None
    return payload, original, int(fmt), width, height, stamp, index


def remove_shared_memory_block(name):
    try:
        from .utils.shm import attach as _attach

        existing_shm = _attach(name)
        existing_shm.close()
        existing_shm.unlink()
        print(f"Shared memory block '{name}' removed.")
    except FileNotFoundError:
        print(f"Shared memory block '{name}' does not exist.")
    except Exception as e:
        print(f"Error removing shared memory block '{name}': {e}")


def source_yuv8_matrix(color_space: str | None) -> str:
    """Canonical 8-bit packer matrix for a probed source colour space (default bt709)."""
    from .utils.YuvMatrices import normalize_matrix
    return normalize_matrix(color_space) or "bt709"


def frame_payload_matrix(frame) -> str:
    """Luma matrix a frame's packed pipe payload carries (8-bit matrix vs 10-bit matrix)."""
    if getattr(frame, "yuv8_output", False) and not getattr(frame, "yuv10_output", False):
        return str(getattr(frame, "yuv8_matrix", "bt709") or "bt709").lower()
    return str(getattr(frame, "yuv10_matrix", "bt709") or "bt709").lower()


def resolve_int8_fit(int8_fit: str | None, quality_preset: str) -> str:
    """The Best/Fast switch picks the body's precision; an explicit --int8_fit wins over it.

    `best` runs the fp16 engine (the picture is the model's own output), `fast` runs the int8 body.
    Plain `--int8_fit` is left alone, which is what every measurement run in harness/docs/wsp passes.
    """
    if quality_preset not in ("best", "fast"):
        raise ValueError(f"quality_preset must be 'best' or 'fast', got {quality_preset!r}")
    if int8_fit is None:
        return "fp16" if quality_preset == "best" else "int8"
    if int8_fit not in ("auto", "int8", "fp16"):
        raise ValueError(f"int8_fit must be auto/int8/fp16, got {int8_fit!r}")
    return int8_fit


#: The crop record a render carries once, before its first frame, so the front end can decode the LMB
#: "original" with the SAME crop the renderer used instead of guessing from the source's size.
def format_borders_line(width, height, x, y):
    """``BORDERS w=<w> h=<h> x=<x> y=<y>`` - the crop the reader was actually handed, as one record.

    The values are the ones passed to :class:`FFmpegRead` (the detected crop, or the full frame), never the
    source's own size: a reader that crops and a compare that does not show two different pictures. The line
    carries nothing else, so the parser on the other side can require the whole line
    (``src/ui/tabs/ProcessTab.py: parse_borders_line``) and treat anything else as unknown instead of half-reading it.
    """
    return f"BORDERS w={int(width)} h={int(height)} x={int(x)} y={int(y)}"


def report_borders(width, height, x, y):
    """Write the one ``BORDERS`` record of this render (see :func:`format_borders_line`).

    Called once, unconditionally, by ``Render.__init__``: a render with detection off reports the full frame,
    and a render whose frame size was never known (an invalid input) logs why there is no record instead of
    inventing a box - the front end reads a missing record as "unknown" and keeps today's uncropped compare.
    """
    box = (width, height, x, y)
    if None in box:
        log("borders: no crop to report (the input frame size was not available)")
        return
    print(format_borders_line(*box), file=sys.stderr, flush=True)


def needs_upscale_hot_reload(extra_restoration_models, interpolate_model) -> bool:
    """Whether the upscale option must be unloaded while the other models build.

    The upscale model is loaded first only to learn its scale; unloading it frees VRAM while the
    extra-restoration and interpolation models build, and it is reloaded afterwards. A single-upscale
    render has no other model to make room for, so the unload/reload would just rebuild an engine
    already loaded in this process.
    """
    return bool(extra_restoration_models) or bool(interpolate_model)


def maybe_hot_unload_upscale(upscale_option, extra_restoration_models, interpolate_model) -> bool:
    """Unload the upscale option only when another model is about to build; returns the reload flag."""
    if not needs_upscale_hot_reload(extra_restoration_models, interpolate_model):
        return False
    upscale_option.hotUnload()
    return True


def maybe_hot_reload_upscale(upscale_option, reload_upscale: bool) -> bool:
    """Reload the upscale option only when it was unloaded for another model."""
    if not reload_upscale:
        return False
    upscale_option.hotReload()
    return True


def _reuse_statistic_policy(configured_stat: str, temporal_reuse_auto: bool):
    """Resolve (configured statistic, auto flag) -> (dual_candidate_mode, initial effective statistic).

    "auto" selects between mean_abs and coarse only when auto tuning is enabled; with
    ``--no_temporal_reuse_auto`` it falls back to mean_abs and the configured threshold.
    """
    configured = str(configured_stat)
    if configured == "auto":
        return bool(temporal_reuse_auto), "mean_abs"
    return False, configured


# W4 pre-scan budget constants (no fixed model frame time is assumed anywhere):
# the model-frame cost is measured from the running engine's own profile when available.
_CALIB_PRESCAN_MIN_DURATION_S = 20.0
_CALIB_PRESCAN_MAX_MODEL_FRAMES = 24
_CALIB_PRESCAN_BUDGET_FRACTION = 0.02   # at most 2% of the estimated model render time
_CALIB_PRESCAN_MAX_BUDGET_S = 20.0      # absolute wall-clock cap on the extra model calls
_CALIB_PRESCAN_LR_MIN_ROWS = 16         # minimum paired LR rows for a confident D1 share
_CALIB_PRESCAN_D1_MARGIN = 0.05         # owner D1: 5 percentage points to prefer coarse
#: LR-only candidate bursts per placement batch. One batch spans the content window evenly;
#: a half-step offset batch is scanned only when the first lacks eligible bursts. Full 5-frame
#: bursts are decoded up front so the eligibility verdict matches the HR burst's frame window.
_CALIB_PRESCAN_LR_SCAN_BATCH = 12
_CALIB_PRESCAN_LR_SCAN_BATCHES = 2
#: Fallback parallel workers for independent short probe decodes (LR scan, burst extraction, extra-wide sweep). Three
#: workers measured best on the 6-core host: the pre-scan fell to ~7.1 s (vs ~7.4 s at 2 and ~7.6 s at 4 workers)
#: because concurrent ffmpeg decoders and numpy luma assessment otherwise contend. Deterministic output is re-merged
#: in candidate order, and a monkeypatched decoder stays sequential. On the first pre-scan on a given machine a
#: bounded probe benchmark picks the fastest candidate from ``_CALIB_PRESCAN_WORKER_CANDIDATES`` and caches it.
_CALIB_PRESCAN_LR_SCAN_WORKERS = 3
_CALIB_PRESCAN_WORKER_CANDIDATES = (1, 2, 3, 4)
_CALIB_PRESCAN_BENCHMARK_VERSION = 1
_CALIB_PRESCAN_BENCHMARK_FILENAME = "prescan-worker-benchmark.json"
_CALIB_PRESCAN_BENCHMARK_TASKS = 8        # tiny synthetic decode+luma tasks per candidate
_CALIB_PRESCAN_BENCHMARK_PER_CANDIDATE_S = 0.5
_CALIB_PRESCAN_BENCHMARK_TOTAL_BUDGET_S = 1.5
#: Streaming auto calibration gives a dark/fade/credits opening time to reach real content.
#: 64 observed frames (~2.7 s) exhausted patience on a 4 s black intro and disabled reuse for
#: the whole render; 600 frames (~25 s at 24 fps) covers a typical studio opening (the measured
#: Pink Panther source had no eligible frame for 522 observed frames) and still bounds an
#: all-dark render. Long seekable clips normally settle in the LR-guided pre-scan instead.
_CALIB_STREAM_MAX_OBSERVED = 600


def _calibration_stream_config(base=None):
    """Apply the streaming patience to ``base`` (or the W1 default config when omitted)."""
    from dataclasses import replace
    if base is None:
        from .utils.CalibrationSampling import CalibrationSamplingConfig
        base = CalibrationSamplingConfig()
    return replace(base, max_observed=_CALIB_STREAM_MAX_OBSERVED)


def _prescan_worker_cache_path(state_path=None):
    """Benchmark state file beside the resolved backend state file, or ``None`` when unavailable.

    The frontend resolves the per-user state directory through ``src/app_paths.py`` and passes
    it as ``gpu_profile_path`` (``<state>/gpu-profile.json``). This backend helper derives a
    sibling state file only from that explicit path, so no cache root or env override is read
    here; direct library callers with the legacy cwd fallback simply skip caching.
    """
    try:
        if not state_path:
            return None
        text = os.fspath(state_path)
        absolute = os.path.abspath(text)
        if os.path.basename(absolute) != GPU_PROFILE_FILENAME:
            return None
        directory = os.path.dirname(absolute)
        if os.path.basename(directory) != "state":
            return None
        return os.path.join(directory, _CALIB_PRESCAN_BENCHMARK_FILENAME)
    except (OSError, TypeError, ValueError):
        return None


def _prescan_worker_topology():
    """Machine/config identity of a worker benchmark, or ``None`` on unsupported hardware.

    Includes logical/effective CPU count, platform and the probe-batch configuration so a
    topology or config change invalidates the cached choice.
    """
    try:
        logical = os.cpu_count()
        if logical is None or int(logical) <= 0:
            return None
        affinity = None
        get_affinity = getattr(os, "sched_getaffinity", None)
        if get_affinity is not None:
            try:
                affinity = len(get_affinity(0))
            except (OSError, ValueError):
                affinity = None
        import platform as _platform
        return {
            "version": _CALIB_PRESCAN_BENCHMARK_VERSION,
            "platform": sys.platform,
            "os": os.name,
            "machine": _platform.machine(),
            "logical_cpus": int(logical),
            "affinity_cpus": affinity,
            "batch": _CALIB_PRESCAN_LR_SCAN_BATCH,
            "batches": _CALIB_PRESCAN_LR_SCAN_BATCHES,
            "candidates": list(_CALIB_PRESCAN_WORKER_CANDIDATES),
            "default": _CALIB_PRESCAN_LR_SCAN_WORKERS,
        }
    except (OSError, TypeError, ValueError):
        return None


def _prescan_worker_topology_key(topology):
    """Stable short digest of a topology dict (caller has already checked it is not None)."""
    import hashlib
    import json
    canonical = json.dumps(topology, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _read_prescan_worker_cache(path=None, topology=None, state_path=None):
    """Cached worker count for this machine/config, or ``None`` on miss/corrupt/unknown state."""
    import json
    try:
        topology = _prescan_worker_topology() if topology is None else topology
        if topology is None:
            return None
        path = _prescan_worker_cache_path(state_path) if path is None else path
        if not path or not os.path.isfile(path):
            return None
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            return None
        if data.get("version") != _CALIB_PRESCAN_BENCHMARK_VERSION:
            return None
        if data.get("key") != _prescan_worker_topology_key(topology):
            return None
        workers = data.get("workers")
        if isinstance(workers, bool) or not isinstance(workers, int):
            return None
        if workers not in _CALIB_PRESCAN_WORKER_CANDIDATES:
            return None
        return workers
    except (OSError, TypeError, ValueError, KeyError):
        return None


def _write_prescan_worker_cache(workers, path=None, topology=None, state_path=None):
    """Persist a benchmark winner atomically; never raises on a read-only/broken cache."""
    import json
    tmp = None
    try:
        if isinstance(workers, bool) or workers not in _CALIB_PRESCAN_WORKER_CANDIDATES:
            return False
        topology = _prescan_worker_topology() if topology is None else topology
        if topology is None:
            return False
        path = _prescan_worker_cache_path(state_path) if path is None else path
        if not path:
            return False
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        payload = {
            "version": _CALIB_PRESCAN_BENCHMARK_VERSION,
            "key": _prescan_worker_topology_key(topology),
            "workers": int(workers),
            "candidates": list(_CALIB_PRESCAN_WORKER_CANDIDATES),
            "topology": topology,
        }
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True)
        os.replace(tmp, path)
        return True
    except (OSError, TypeError, ValueError):
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        return False


def _prescan_probe_unit(_index=0):
    """One tiny independent decode+luma workload (no ffmpeg, no GPU, no source read).

    Allocates a small synthetic frame buffer and performs the numpy luma mean/range math
    that contends with concurrent ffmpeg probe decodes, without touching the video source.
    """
    buf = np.full((32, 64), 64 + (_index % 32) * 3, dtype=np.uint8)
    y = buf.astype(np.float32) * (255.0 / 219.0) - 16.0
    return float(y.mean() + y.std())


def _default_prescan_worker_probe(workers, *, tasks=_CALIB_PRESCAN_BENCHMARK_TASKS,
                                  per_candidate_timeout=_CALIB_PRESCAN_BENCHMARK_PER_CANDIDATE_S):
    """Time a bounded parallel probe batch for ``workers``; ``None`` on timeout/error.

    Only uses ``ThreadPoolExecutor`` and tiny numpy tasks, so a benchmark is cheap, bounded
    and never decodes the source video or loads a model.
    """
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
    try:
        start = _perf_counter()
        deadline = start + float(per_candidate_timeout)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_prescan_probe_unit, i) for i in range(tasks)]
            for future in futures:
                remaining = deadline - _perf_counter()
                if remaining <= 0.0:
                    return None
                future.result(timeout=remaining)
        elapsed = _perf_counter() - start
        return elapsed if math.isfinite(elapsed) and elapsed >= 0.0 else None
    except (FutureTimeout, OSError, RuntimeError, ValueError):
        return None


def _benchmark_prescan_workers(probe=None, *, candidates=_CALIB_PRESCAN_WORKER_CANDIDATES,
                               budget_s=_CALIB_PRESCAN_BENCHMARK_TOTAL_BUDGET_S,
                               clock=_perf_counter, default=_CALIB_PRESCAN_LR_SCAN_WORKERS):
    """Pick the fastest worker count for a bounded probe, or ``default`` on failure/timeout.

    ``probe(workers)`` returns elapsed seconds (or ``None`` on failure). The whole benchmark
    is limited by ``budget_s`` on ``clock``; candidates that exceed the remaining budget or
    raise are skipped. Ties prefer ``default`` and then the smaller worker count so the
    choice is stable.
    """
    probe = _default_prescan_worker_probe if probe is None else probe
    try:
        deadline = clock() + float(budget_s)
        timings = {}
        for workers in candidates:
            workers = int(workers)
            if workers not in _CALIB_PRESCAN_WORKER_CANDIDATES:
                continue
            if clock() >= deadline:
                break
            try:
                elapsed = probe(workers)
            except Exception:
                continue
            if elapsed is None:
                continue
            elapsed = float(elapsed)
            if not math.isfinite(elapsed) or elapsed < 0.0:
                continue
            timings[workers] = elapsed
            if clock() >= deadline:
                break
        if not timings:
            return default, timings
        best = min(timings.values())
        winner = min(timings, key=lambda w: (abs(timings[w] - best) > 1e-9,
                                             abs(w - default), w))
        return winner, timings
    except Exception:
        return default, {}


def _resolve_prescan_worker_count(*, probe=None, path=None, topology=None,
                                  state_path=None, clock=_perf_counter,
                                  default=_CALIB_PRESCAN_LR_SCAN_WORKERS):
    """Cached benchmark winner, running and persisting one bounded benchmark on first launch.

    Every failure mode (unsupported hardware, probe exception, timeout, unwritable or
    corrupt cache) resolves to ``default`` and never raises.
    """
    try:
        topo = _prescan_worker_topology() if topology is None else topology
        if topo is None:
            return default
        cached = _read_prescan_worker_cache(path, topo, state_path)
        if cached is not None:
            return cached
        winner, timings = _benchmark_prescan_workers(probe, clock=clock, default=default)
        if winner not in _CALIB_PRESCAN_WORKER_CANDIDATES:
            return default
        if timings:
            _write_prescan_worker_cache(winner, path, topo, state_path)
        return winner
    except Exception:
        return default


def _lr_scan_candidate_starts(lo, hi, count, *, offset=0):
    """Deterministic candidate burst start frames across ``[lo, hi]``.

    Batch 0 includes both endpoints; batch 1 visits the midpoints between batch 0's
    points, so a second pass covers the whole content window without repeating a seek.
    """
    if count <= 0 or hi < lo:
        return []
    if count == 1:
        return [int(round((lo + hi) / 2.0))] if offset == 0 else []
    span = float(hi - lo)
    if offset == 0:
        return [int(round(lo + span * i / (count - 1))) for i in range(count)]
    return [int(round(lo + span * (i + 0.5) / (count - 1))) for i in range(count - 1)]


def _choose_lr_scan_bursts(evaluated, burst_frames, target):
    """Choose up to ``target`` LR-eligible burst starts, preferring full bursts spread out."""
    if target <= 0:
        return []
    full = sorted(start for start, accepted in evaluated.items()
                  if accepted >= burst_frames)
    if len(full) >= target:
        if target == 1:
            return [full[len(full) // 2]]
        chosen, last = [], -1
        for i in range(target):
            index = int(round(i * (len(full) - 1) / (target - 1)))
            index = min(max(index, last + 1), len(full) - (target - i))
            chosen.append(full[index])
            last = index
        return chosen
    chosen = list(full)
    partial = sorted(((accepted, start) for start, accepted in evaluated.items()
                      if 0 < accepted < burst_frames), key=lambda item: (-item[0], item[1]))
    for _, start in partial:
        if len(chosen) >= target:
            break
        chosen.append(start)
    return sorted(set(chosen))


class Render:
    """
    Subclass of FFmpegRender
    FFMpegRender options:
    inputFile: str, The path to the input file.
    outputFile: str, The path to the output file.
    interpolateTimes: int, this sets the multiplier for the framerate when interpolating, when only upscaling this will be set to 1.
    encoder: str, The exact name of the encoder ffmpeg will use (default=libx264)
    pixelFormat: str, The pixel format ffmpeg will use, (default=yuv420p)

    interpolateOptions:
    interpolationMethod
    upscaleModel
    backend (pytorch,ncnn,tensorrt)
    device (cpu,cuda)
    precision (float16,float32)

    NOTE:
    Everything in here has to happen in a specific order:
    Get the video properties (res,fps,etc)
    set up upscaling/interpolation, this gets the scale for upscaling if upscaling is the current task
    assign framechunksize to a value, as this is needed to catch bytes and set up shared memory
    set up shared memory
    """

    # W3: views on `_reuseController` once one exists, plain attributes on bare/legacy objects.
    # A bare `object.__new__(Render)` in an offscreen test has no controller and keeps working with
    # direct attribute assignment; a real Render has one owner for these three pieces of state.
    @property
    def temporalReuse(self):
        controller = self.__dict__.get("_reuseController")
        return controller.gate if controller is not None else self.__dict__.get("temporalReuse")

    @temporalReuse.setter
    def temporalReuse(self, value):
        controller = self.__dict__.get("_reuseController")
        if controller is not None:
            controller.gate = value
        else:
            self.__dict__["temporalReuse"] = value

    @property
    def temporalCorrection(self):
        controller = self.__dict__.get("_reuseController")
        return controller.corrector if controller is not None else self.__dict__.get("temporalCorrection")

    @temporalCorrection.setter
    def temporalCorrection(self, value):
        controller = self.__dict__.get("_reuseController")
        if controller is not None:
            controller.corrector = value
        else:
            self.__dict__["temporalCorrection"] = value

    @property
    def _lastRenderedFrame(self):
        controller = self.__dict__.get("_reuseController")
        return controller.cached_final if controller is not None else self.__dict__.get("_lastRenderedFrame")

    @_lastRenderedFrame.setter
    def _lastRenderedFrame(self, value):
        controller = self.__dict__.get("_reuseController")
        if controller is not None:
            controller.remember_cache(value)
        else:
            self.__dict__["_lastRenderedFrame"] = value

    def __init__(
        self,
        inputFile: str,
        outputFile: str,
        # backend settings
        backend="pytorch",
        device="default",
        precision="float16",
        pytorch_gpu_id: int = 0,
        ncnn_gpu_id: int = 0,
        cwd: str = os.getcwd(),
        # W3 service paths: the frontend passes the resolved `src/app_paths.py` values on
        # --gpu_profile_path/--ffmpeg_log_file/--mpv_log_file. None keeps the legacy `<cwd>`
        # fallback for direct library callers; no cache root is constructed in the backend.
        gpu_profile_path: str | os.PathLike | None = None,
        ffmpeg_log_file: str | os.PathLike | None = None,
        mpv_log_file: str | os.PathLike | None = None,
        # model settings
        upscaleModel=None,
        interpolateModel=None,
        interpolateFactor: int = 1,
        extraRestorationModels=None,
        sceneDetectModel: str = None,
        tile_size=None,
        drba=False,
        # ffmpeg settings
        ffmpeg_path: str = "./bin/ffmpeg",
        start_time=None,
        end_time=None,
        custom_encoder: str = "libx264",
        pixelFormat: str = "yuv420p",
        benchmark: bool = False,
        overwrite: bool = False,
        crf: str = "18",
        video_encoder_preset: str = "libx264",
        audio_encoder_preset: str = "aac",
        subtitle_encoder_preset: str = "srt",
        audio_bitrate: str = "192k",
        border_detect: bool = False,
        hdr_mode: bool = False,
        merge_subtitles: bool = True,
        # misc
        pause_shared_memory_id=None,
        # The pane's composited-frame block (a GUI-owned segment, see utils/DisplayChannel.py).
        # None = no viewer, nothing is paid. `seek_state_id` is a retired legacy CLI parameter kept
        # for wire/CLI compatibility only: seeks read the output file in the pane, so nothing writes or
        # reads that block.
        display_state_id: str | None = None,
        display_size: tuple[int, int] | None = None,
        seek_state_id: str | None = None,
        display_box_id: str | None = None,
        #: The render-status record (see utils/DisplayChannel.py), a GUI-owned pid-scoped segment.
        status_state_id: str | None = None,
        sceneDetectMethod: str = "pyscenedetect",
        sceneDetectSensitivity: float = 3.0,
        trt_optimization_level: int | str = "auto",
        trt_dynamic_shapes: bool = False,
        override_upscale_scale: int | None = None,
        UHD_mode: bool = False,
        slomo_mode: bool = False,
        dynamic_scaled_optical_flow: bool = False,
        ensemble: bool = False,
        output_to_mpv: bool = False,
        # A preview render writes a container a reader can follow while the file grows (fragmented mp4);
        # an export keeps `+faststart`. Passed straight to the writer, never derived here.
        preview_render: bool = False,
        trt_timing_iters: int = 8,
        trt_streams: int = 1,
        trt_tiling_level: str = "full",
        tile_reuse: bool = False,
        tile_reuse_size: int = 512,
        tile_reuse_threshold: float = 0.35,
        temporal_reuse: bool = True,
        # The SHIPPED runtime has reuse ON, and the decision does not live in this default: `backend/rve-backend.py`
        # declares `--temporal_reuse` with `default=True` (plus `--no_temporal_reuse` as the opt-out), and the app's
        # `build_command` passes `--no_temporal_reuse` when its box is unchecked (`src/render/render_command.py`). This
        # argument is what a DIRECT library caller gets when it omits it, so it mirrors the CLI. (The comment here
        # used to say "OFF since 2026-11-18": that decision was reversed on 2026-11-20 - 0/130 frames over the 0.1%
        # bar on the calibration cut, 1.87x on the render loop - and this default had stayed behind.)
        temporal_reuse_threshold: float = 5.0,
        temporal_reuse_statistic: str = "mean_abs",
        int8_fit: str | None = None,
        temporal_reuse_max_block_mean: float | None = None,
        temporal_reuse_max_chain: int = 4,
        # 0/None = off. 40 is the TheAnimeScripter value and is right for clean anime, but on
        # grainy film a single ringing pixel exceeds it: measured 43 vetoes in 94 frames and
        # reuse collapsed to 1.1% (vs 46.8% with the veto off).
        temporal_reuse_pixel_veto: float | None = 0.0,
        temporal_reuse_auto: bool = True,
        # The gate's translation estimate, applied to the cached picture before the residual correction.
        # Without it a reuse keeps the previous frame's geometry, i.e. the drawing jumps by the scan's
        # wobble (0.1-0.5 px here) - small, but the one thing a reuse must not do on line art.
        temporal_reuse_warp: bool = True,
        # the correction the reused frame gets. Without it the gate re-emits the reference's
        # picture verbatim, which loses everything that changed (measured 37/130 over the bar);
        # with it the frequency-split residual takes that to 0/130 on the calibration cut.
        temporal_reuse_correction: bool = True,
        # machine-readable run report: what ran, on what, and what each stage cost. `harness.ingest`
        # turns it into records, so "it got slower" becomes a number with a commit and a card instead
        # of a memory. None = do not write one.
        report_path: str | None = None,
        # Source-PTS sidecar path (the frontend computes it in its service reports folder);
        # None = beside the output, the direct-backend-run behaviour.
        srcpts_path: str | None = None,
        quality_preset: str = "best",
        preflight: str = "auto",
        preflight_extra_frames: int = 0,
        # Internal measurement lever (no UI): disable the bounded LR-guided calibration
        # pre-scan to force the W3 streaming eligibility-filter path.
        temporal_reuse_prescan: bool = True,
    ):
        # Phase bookkeeping for this JOB: once-per-job lines and the progress window are per
        # instance, so a second render never inherits the first one's marks or its last tick.
        self._phases = JobPhases()
        self._progress = ProgressLimiter()
        _t_init = _perf_counter()
        self.inputFile = inputFile
        self.backend = backend
        self.upscaleModel = upscaleModel
        self.interpolateModel = interpolateModel
        # decided here, before setupUpscale() builds the engine (tile reuse changes its shape)
        self.tileReuseSize = tile_reuse_size
        self.tileReuseThreshold = tile_reuse_threshold
        self.tileReusePad = 18            # LR halo the tile path uses (receptive radius)
        self.tileReuseMaxChain = 2
        self.temporalReuseThreshold = temporal_reuse_threshold
        # the probe runs BEFORE the gate object exists (setupUpscale precedes the gate block), so the
        # filter has to come from the configuration, not from the gate
        self.temporalReuseStatistic = temporal_reuse_statistic
        # Effective statistic used by the probe, calibration, choice application and report. Equal
        # to the configured statistic except in "auto" mode, where it is switched once at settle.
        self._reuse_statistic_effective = ("mean_abs" if str(temporal_reuse_statistic) == "auto"
                                           else str(temporal_reuse_statistic))
        self._auto_statistic_dual = False
        self._auto_dual_settled = False
        self._auto_selected_statistic = None
        self._auto_candidates = {}
        self._auto_mode = None
        self._auto_fallback_reason = None
        self._calib_gates = {}
        self._calib_tuners = {}
        self._calib_shared = []
        self._calib_settle_at = 0
        # W3 streaming calibration sampling: populated only for dual auto calibration.
        self._calib_sampling_config = None
        self._calib_coverage = None
        self._calib_prev_luma = None
        self._calib_sampling_summary = None
        self._calib_luma_fallbacks = 0
        # W4 bounded pre-scan: one attempt before the main loop, pure fallback to W3 streaming.
        self._calib_pre_scan_enabled = bool(temporal_reuse_prescan)
        self._calib_pre_scan = None
        self._calib_pre_scan_tried = False
        self._calib_pre_scan_plan = None
        self._calib_prescan_workers = None
        self._calib_prescan_worker_resolver = None
        self._calib_probe_extractor = None
        self._calib_model_seconds_per_frame = None
        self._calib_lr_share_rows = []
        self._calib_rgb_acceptance_available = False
        self._calib_tuner_common_kwargs = None
        self.temporalReuseMaxChain = temporal_reuse_max_chain
        self.temporalReuseWarp = bool(temporal_reuse_warp)
        self.ffmpegPath = ffmpeg_path
        if quality_preset not in ("best", "fast"):
            raise ValueError(f"quality_preset must be 'best' or 'fast', got {quality_preset!r}")
        self.qualityPreset = quality_preset
        # The window's Best/Fast switch is the int8 switch (2026-11-18). The gate it used to control is
        # off by default, so the old meaning was dead. `None` means "follow the preset"; an explicit
        # --int8_fit still wins, which is what every measurement run in harness/docs/wsp uses.
        # "auto" asks the probe; "int8"/"fp16" force it, for measurement only
        self.int8FitPreset = resolve_int8_fit(int8_fit, quality_preset)
        self.int8Fit = self.int8FitPreset
        self.tileReuseMode = tile_reuse if isinstance(tile_reuse, str) else (
            "on" if tile_reuse else "off")
        self.tileReuse = bool(
            self.tileReuseMode != "off" and self.upscaleModel and not self.interpolateModel
            and self.backend in ("pytorch", "tensorrt")
        )
        self.tilesize = tile_size
        self.device = device
        self.precision = precision
        self.interpolateFactor = interpolateFactor
        # max timestep is a hack to make sure ncnn cache frames too early, and ncnn breaks if i modify the code at all so ig this is what we are doing
        # also used to help with performace and caching
        self.maxTimestep = (interpolateFactor - 1) / interpolateFactor
        self.ceilInterpolateFactor = math.ceil(self.interpolateFactor)
        
        # self.setupRender = self.returnFrame  # set it to not convert the bytes to array by default, and just pass chunk through
        self.setupFrame0 = None
        self.interpolateOption = None
        self.upscaleOption = None
        self.isPaused = False
        self.drba = drba
        self.sceneDetectModelPath = sceneDetectModel
        self.sceneDetectMethod = sceneDetectMethod
        self.sceneDetectSensitivty = sceneDetectSensitivity
        self.trt_optimization_level = trt_optimization_level
        self.trt_tiling_level = trt_tiling_level
        self.trt_timing_iters = trt_timing_iters
        self.trt_streams = trt_streams
        self.preflight = normalize_preflight(preflight)
        self.trt_flavor_decision = None
        self.trt_flavor = None
        if self.backend == "tensorrt":
            from .pytorch.trt_flavor import (
                FlavorUnavailableError,
                active_decision,
                bootstrap_flavor,
                flavor_deferred,
                legacy_runtime_decision,
                set_active_decision,
            )
            # Selection happens once per render process; the flavor is part of every engine name.
            if active_decision() is None and flavor_deferred(self.preflight):
                self.trt_flavor_decision = None
                self.trt_flavor = None
                log("TensorRT flavor: deferred for --preflight auto until model/frame estimate")
            else:
                decision = active_decision()
                if decision is None:
                    try:
                        decision = bootstrap_flavor(preflight=self.preflight)
                    except FlavorUnavailableError:
                        decision = legacy_runtime_decision()
                        if decision is None:
                            raise
                        set_active_decision(decision)
                self.trt_flavor_decision = decision
                self.trt_flavor = decision.resolved
                log(f"TensorRT flavor: {self.trt_flavor} ({decision.reason})")
        try:
            self.preflight_extra_frames = max(0, int(preflight_extra_frames or 0))
        except (TypeError, ValueError):
            self.preflight_extra_frames = 0

        self.uncacheNextFrame = False
        self.UHD_mode = UHD_mode
        self.dynamic_scaled_optical_flow = dynamic_scaled_optical_flow
        self.ensemble = ensemble
        self.pytorch_gpu_id = pytorch_gpu_id
        self.ncnn_gpu_id = ncnn_gpu_id
        self.outputFrameChunkSize = None
        self.hdr_mode = hdr_mode
        self.override_upscale_scale = override_upscale_scale
        self.trt_dynamic_shapes = trt_dynamic_shapes
        self.extraRestorationModels = []
        
        if cwd:
            log("Working Directory: " + cwd)
        else:
            cwd = os.getcwd()
            log("No Working Directory specified, using current directory: " + cwd)
        self.cwd = cwd
        self.gpu_profile_path = (os.fspath(gpu_profile_path) if gpu_profile_path
                                 else os.path.join(cwd, GPU_PROFILE_FILENAME))
        self._ffmpeg_log_file = os.fspath(ffmpeg_log_file) if ffmpeg_log_file else None
        self._mpv_log_file = os.fspath(mpv_log_file) if mpv_log_file else None
        for _service_path in (self.gpu_profile_path, self._ffmpeg_log_file, self._mpv_log_file):
            if _service_path:
                os.makedirs(os.path.dirname(os.path.abspath(_service_path)), exist_ok=True)
        _t_probe = _perf_counter()
        videoInfo = OpenCVInfo(input_file=inputFile, start_time=start_time, end_time=end_time, ffmpeg_path=ffmpeg_path)
        if not videoInfo.is_valid_video:
            log("Input video is not valid!")
        
        # A whole-file render has no end bound: the old synthesized `end_time` was
        # `CAP_PROP_FRAME_COUNT / rounded_fps` (9752 / 23.98 = 406.672 s for a 406.740 s stream) and its `-t` cut the
        # last frame off (measured 2026-12-14: 9751 of 9752 frames, clean exit failed by the completeness check).
        from .utils.Segment import read_bounds
        start_time, end_time = read_bounds(start_time, end_time)

        self.width, self.height = videoInfo.get_width_x_height()
        self.originalWidth = self.width
        self.originalHeight = self.height
        input_pix_fmt = videoInfo.get_pixel_format()
        self.borderX = 0
        self.borderY = 0  # set borders for cropping automatically to 0, will be overwritten if borders are detected
        # The renderer's progress denominator is the probe's ONE frame count, and the log names the reading that
        # answered it (a container declaration, a demux count or the slots estimate): the progress bar and the
        # window must not be able to disagree about how many source frames a file has.
        source_count = videoInfo.frame_count()
        self.totalInputFrames = int(source_count)
        self.totalOutputFrames = int(
            self.totalInputFrames * self.ceilInterpolateFactor
        )
        self.fps = videoInfo.get_fps()
        log(f"phase: video probe {(_perf_counter() - _t_probe) * 1000.0:.0f} ms "
            f"({self.width}x{self.height}, {self.totalInputFrames} frames [{source_count.measured}], "
            f"{self.fps:.3f} fps)")

        # The render-status block (its own pid-scoped segment, see utils/DisplayChannel.py): the numbers the
        # pane used to scrape out of this process's stdout. Created BEFORE the engines are built so the
        # building-engine phase is on the slot, and written beside every log line, never instead of one.
        # None = no viewer; the render pays one `set()` per frame and nothing else.
        self.statusChannel = None
        if status_state_id:
            try:
                self.statusChannel = StatusChannel(status_state_id, engine=engine_code(self.backend))
                if self.statusChannel.attached:
                    log(f"status: publishing to '{status_state_id}' (backend {self.backend})")
                    self._write_status(0, phase=PHASE_PREPARING)
                else:
                    log(f"status: block '{status_state_id}' is not usable; the pane reads no status")
            except Exception as _status_exc:   # a pane must never cost the export
                log(f"status: channel setup failed ({_status_exc}); the render runs without it")
                self.statusChannel = None
        color_space = videoInfo.get_color_space()
        # The pipe packer's luma matrix follows the SOURCE's colour space, not the bit depth: "HDR mode" here is also
        # the 10-bit switch, and a 10-bit bt709 clip packed with bt2020 coefficients measured mean |d| 3.72 against the
        # rgb48 reference where bt709 measured 1.92 (2026-11-23, 1440x1080, 24 frames).
        # `matrix_for_colour_space` also gives untagged HDR its documented bt2020 default (the old
        # startswith check returned bt709 while swscale defaulted to bt601).
        from .utils.yuv_intake import matrix_for_colour_space

        self.yuv10Matrix = matrix_for_colour_space(color_space, hdr_mode=bool(hdr_mode))
        # 8-bit packer matrix follows the same source declaration, canonicalised through YuvMatrices
        # (bt709 default; bt601 for smpte170m/bt470bg; bt2020 for bt2020/bt2020nc/bt2020c).
        self.yuv8Matrix = source_yuv8_matrix(color_space)
        color_primaries = videoInfo.get_color_primaries()
        color_transfer = videoInfo.get_color_transfer()
        try:
            color_range = videoInfo.get_color_range()
        except Exception:
            color_range = None
        # 10-bit SDR sources: keep them 16-bit through the pipe instead of quantising to
        # rgb24 (the 8-bit round trip caps the conversion at ~44 dB vs ~79.5 dB).
        # Torch/TensorRT interpolators work on float tensors like the upscaler, so they keep
        # the same deep-colour pipe; the byte-based ncnn interpolator stays 8-bit.
        try:
            source_bitdepth = videoInfo.get_bit_depth() or 8
        except Exception:
            source_bitdepth = 8
        deep_stage = self.backend in ("pytorch", "tensorrt")
        high_bitdepth = (hdr_mode or source_bitdepth >= 10) and (
            not self.interpolateModel or deep_stage)
        if high_bitdepth and not hdr_mode:
            log(f"10-bit source detected: keeping the pipeline at 16 bit (was rgb24)")
        self.high_bitdepth = high_bitdepth

        video_encoder = EncoderSettings(video_encoder_preset)
        # NVENC wants P010 and repacks planar internally (~1.5 ms/frame at 2160p), but the
        # P010 pipe is NOT validated end to end here: the packing matches the planar decode
        # bit-exactly in isolation, yet a full render through hevc_nvenc diverges from the
        # planar reference (31 dB). An opt-in, not a default, until that is explained.
        # The 8-bit planar YUV pipe (`RVE_YUV8`, on by default) halves the per-frame D2H
        # (24.9 -> 12.4 MB at 4K) and removes ffmpeg's CPU scale filter; torch stages pack on
        # the GPU and every other path (no model, ncnn/onnx, override resize) uses the generic
        # NumPy packer (see resolve_pipe_pixel_format).
        torch_stage = bool(self.upscaleModel or extraRestorationModels or interpolateModel)
        self.pipePixelFormat = resolve_pipe_pixel_format(
            high_bitdepth,
            backend=self.backend,
            torch_stage=torch_stage,
            override_upscale_scale=bool(override_upscale_scale),
            declared_color_space=color_space,
            encoder_tag=video_encoder.getPresetTag(),
            yuv8_matrix=getattr(self, "yuv8Matrix", "bt709"),
        )
        audio_encoder = EncoderSettings(audio_encoder_preset, type="audio")
        subtitle_encoder = EncoderSettings(subtitle_encoder_preset, type="subtitle")

        if border_detect:  # border detect has to be put before everything, to overwrite the width and height
            print("Detecting borders", file=sys.stderr)
            # Cache beside the report (or the output): the input can be a read-only source, so the
            # decision never goes into its directory. A second render of the same input re-reads it.
            borderDetect = BorderDetect(
                inputFile=self.inputFile,
                ffmpeg_path=ffmpeg_path,
                cache_path=cache_location(output_path=outputFile, report_path=report_path),
            )
            self.width, self.height, self.borderX, self.borderY = (
                borderDetect.getBorders()
            )
            log(
                f"Detected borders: Width,Height:{self.width}x{self.height}, X,Y: {self.borderX}x{self.borderY}"
            )

        # The one machine-readable record of the crop this render used, for the LMB compare: the front end
        # parses it out of this process's output and decodes the SOURCE with the same box, so the two pictures
        # differ by the upscaler's own work rather than by a cropped-versus-uncropped framing. Emitted on EVERY
        # render (also with border detection off, where the box is the full frame), before the reader is built
        # and long before the first frame is written.
        report_borders(self.width, self.height, self.borderX, self.borderY)

        log("Using backend: " + self.backend)

        # Reader prefetch overlaps the engine build: every input decision (probe, borders, colour,
        # bit depth, pipe format) is settled above, so the reader's child ffmpeg can start filling
        # its 25-frame queue while the model wrappers and engines prepare on this thread. Its
        # stdout pipe must drain continuously: `start_reader_thread()` starts the queue reader
        # right away so ffmpeg never blocks on a full pipe. Frame order, PTS and first-frame
        # content are unchanged - the queue's FIFO is the same one the render loop always read.
        _t_reader = _perf_counter()
        #: Name every published picture by the SOURCE frame's PTS instead of the pipe counter, and rebuild the CFR output
        #: the counter used to get for free (duplicate the previous frame at a PTS gap). ON by default: a compare against
        #: a name that no source frame carries is meaningless, and the export's own accounting is preserved by the
        #: rebuild below (measured: 495 output frames either way). `RVE_STAMPED_FRAMES=0` is the escape hatch.
        self.stamped_frames = str(os.environ.get("RVE_STAMPED_FRAMES", "1")).strip() != "0"
        self._last_source_pts = None
        self._last_payload = None
        self._out_src_pts = []
        #: The sidecar handle, opened on the first queued picture and flushed per line: the pane's LIVE tail reads this
        #: file while the render is still writing (see `_note_written_pts`).
        self._names_handle = None
        self.readBuffer = FFmpegRead(  # input width
            inputFile=inputFile,
            width=self.width,
            height=self.height,
            start_time=start_time,
            end_time=end_time,
            borderX=self.borderX,
            borderY=self.borderY,
            hdr_mode=hdr_mode,
            backend=self.backend,
            device=self.device,
            gpu_id=self.pytorch_gpu_id if self.backend in ["pytorch","tensorrt"] else self.ncnn_gpu_id,
            dtype=self.precision,
            color_space=color_space,
            color_primaries=color_primaries,
            color_transfer=color_transfer,
            color_range=color_range,
            high_bitdepth=high_bitdepth,
            input_pixel_format=input_pix_fmt,
            ffmpeg_path=ffmpeg_path,
            stamp_pts=self.stamped_frames,
        )
        self.ffmpegReadThread = self.readBuffer.start_reader_thread()
        log(f"phase: reader open {(_perf_counter() - _t_reader) * 1000.0:.0f} ms")

        # The engine build below is the long silent stretch the pane used to learn from the stdout words
        # "This may take a while": the slot says it in the phase byte (the log line is untouched).
        self._write_status(0, phase=PHASE_BUILDING_ENGINE)
        try:
            # upscale has to be called first to get the scale of the upscale model
            _reload_upscale = False
            if upscaleModel:
                _t_model = _perf_counter()
                self.setupUpscale()
                _reload_upscale = maybe_hot_unload_upscale(
                    self.upscaleOption, extraRestorationModels, interpolateModel)
                log(f"phase: model load upscale '{os.path.basename(str(self.upscaleModel))}' "
                    f"{(_perf_counter() - _t_model) * 1000.0:.0f} ms")
                log("Using Upscaling Model: " + self.upscaleModel)
            else:
                self.upscaleTimes = 1  # if no upscaling, it will default to 1
                self.modelScale = 1
            

        
            if extraRestorationModels:
                for model in extraRestorationModels:
                    _t_model = _perf_counter()
                    extraRestoration = self.setupExtraRestoration(model)
                    if extraRestoration:
                        if hasattr(extraRestoration, "yuv10_matrix"):
                            extraRestoration.yuv10_matrix = getattr(self, "yuv10Matrix", "bt709")
                        if hasattr(extraRestoration, "yuv8_matrix"):
                            extraRestoration.yuv8_matrix = getattr(self, "yuv8Matrix", "bt709")
                        log("Using Extra Restoration Model: " + model)
                        self.extraRestorationModels.append(extraRestoration)
                        extraRestoration.hotUnload()  # unload model to free up memory for trt enging building
                        log(f"phase: model load restoration '{os.path.basename(str(model))}' "
                            f"{(_perf_counter() - _t_model) * 1000.0:.0f} ms")
        

            if interpolateModel:
                _t_model = _perf_counter()
                self.setupInterpolate()
                log(f"phase: model load interpolation '{os.path.basename(str(self.interpolateModel))}' "
                    f"{(_perf_counter() - _t_model) * 1000.0:.0f} ms")
                log("Using Interpolation Model: " + self.interpolateModel)

            if upscaleModel and _reload_upscale: # reload after the other models built (unloaded only for that)
                maybe_hot_reload_upscale(self.upscaleOption, _reload_upscale)
                log(f"debug: after hotReload option={id(self.upscaleOption)} int8Fit={getattr(self.upscaleOption,'int8Fit','<unset>')}",
                    level=LEVEL_DEBUG)

            for extraRestoration in self.extraRestorationModels:
                extraRestoration.hotReload()


        except BaseException as error:
            self._abort_early_reader(f"{type(error).__name__}: {error}")
            raise
        # Every engine this job needs is built; the writer and the first frame are still ahead.
        self._write_status(0, phase=PHASE_PREPARING)
        if self.modelScale and self.override_upscale_scale:
            if int(self.modelScale) == int(self.override_upscale_scale):
                log("Override upscale scale is set to the same value as the model scale, this will not change the output resolution.")
                self.override_upscale_scale = False
        
        log(f"Upscale Times: {self.override_upscale_scale if self.override_upscale_scale else self.upscaleTimes}")
        log(f"Interpolate Factor: {self.interpolateFactor}")
        log(f"Total Output Frames: {self.totalOutputFrames}")
        log("Model Scale: " + str(self.modelScale))
        log("HDR Mode: " + str(hdr_mode))

        # The writer needs `upscaleTimes` from model setup above, so it is constructed here by
        # default (also when --override_upscale_scale is set): only the reader prefetch overlaps
        # the engine build.
        from .io.ffmpeg_write import resolve_output_pixel_format
        pixelFormat = resolve_output_pixel_format(
            pixelFormat, self.high_bitdepth, bool(self.interpolateModel))
        _t_writer = _perf_counter()
        self.writeBuffer = FFmpegWrite(
            inputFile=inputFile,
            outputFile=outputFile,
            width=self.width,
            height=self.height,
            start_time=start_time,
            end_time=end_time,
            fps=self.fps,
            crf=crf,
            audio_bitrate=audio_bitrate,
            pixelFormat=pixelFormat,
            overwrite=overwrite,
            custom_encoder=custom_encoder,
            benchmark=benchmark,
            slowmo_mode=slomo_mode,
            upscaleTimes=self.upscaleTimes if not self.override_upscale_scale else self.override_upscale_scale,
            interpolateFactor=self.interpolateFactor,
            ceilInterpolateFactor=self.ceilInterpolateFactor,
            video_encoder=video_encoder,
            audio_encoder=audio_encoder,
            subtitle_encoder=subtitle_encoder,
            mpv_output=output_to_mpv,
            hdr_mode=hdr_mode,
            merge_subtitles=merge_subtitles,
            color_space=color_space,
            color_primaries=color_primaries,
            color_transfer=color_transfer,
            color_range=color_range,
            high_bitdepth=high_bitdepth,
            pipe_input_pixel_format=getattr(self, "pipePixelFormat", "yuv420p10le"),
            ffmpeg_path=ffmpeg_path,
            **({"ffmpeg_log_file": self._ffmpeg_log_file} if self._ffmpeg_log_file else {}),
            preview=preview_render,
        )
        log(f"phase: writer/encoder init {(_perf_counter() - _t_writer) * 1000.0:.0f} ms")

        self.informationHandler = InformationWriteOut(
            paused_shared_memory_id=pause_shared_memory_id,
            outputWidth=self.originalWidth * (self.override_upscale_scale or self.upscaleTimes),
            outputHeight=self.originalHeight * (self.override_upscale_scale or self.upscaleTimes),
            totalOutputFrames=self.totalOutputFrames,
        )

        self.reportPath = report_path
        self.srcptsPath = srcpts_path
        self._names_path = None
        # The pane's block: sized by the GUI, written only while the pane asks. Building it is cheap -
        # no GPU work happens until the first frame is actually published (utils/DisplayStager.py).
        self.displayEvery = max(1, int(os.environ.get("RVE_DISPLAY_EVERY", "1") or 1))
        self.displayChannel = None
        self.displayStager = None
        self.displayBox = None
        self._displayCounter = 0
        if display_state_id:
            try:
                from .utils.DisplayChannel import DisplayChannel
                from .utils.DisplayStager import DisplayStager

                box = tuple(display_size) if display_size else (640, 360)
                self.displayChannel = DisplayChannel(display_state_id, box=box)
                if self.displayChannel.attached:
                    self.displayStager = DisplayStager(box[0], box[1])
                    # The pane asks for a box here; the writer answers with what the slot really holds. A resize inside
                    # the allocated maximum needs no reallocation at all.
                    if display_box_id:
                        from .utils.DisplayChannel import DisplayBoxState

                        self.displayBox = DisplayBoxState(display_box_id)
                    log(f"display: publishing to '{display_state_id}' at most every "
                        f"{self.displayEvery} rendered frame(s), box {box[0]}x{box[1]}")
                else:
                    log(f"display: block '{display_state_id}' is not usable; the pane stays empty")
            except Exception as _display_exc:   # a pane must never cost the export
                log(f"display: channel setup failed ({_display_exc}); the render runs without it")
                self.displayChannel = None
                self.displayStager = None
        # Seeks are answered by the pane's reader over the frame the renderer WROTE to the output file,
        # never by this loop. An on-demand decode + model pass here ran INSIDE the export and stalled it
        # once per served press; there is no seek request block, resident decoder or grid probe now.
        # The streaming publish below (`_publish_display`, gated by `wanted`) is unchanged - playback
        # is not a seek.

        # created together with the gate, below; None means a reused frame is emitted verbatim
        self.temporalCorrection = None
        # Default before the gate block: the restoration path (denoise/deblur/decompress) reads the gate's
        # scene-cut/depth facts even when no gate was created (a stage that is not the upscale-only case), and a
        # missing attribute crashed the render thread with `'Render' object has no attribute 'temporalReuse'`
        # (live 2026-12-14, denoise DRUNET + 2x-AnsiScale). `getattr(None, ...)` answers the same defaults.
        self.temporalReuse = None
        self.temporalReuseCorrection = bool(temporal_reuse_correction)
        # always present: the render loop asks about it on every frame, including runs with
        # --no_temporal_reuse where no gate is created (missing it crashed the render thread).
        # This has to come BEFORE the gate block, which assigns the real tuner - placing it
        # after silently disabled auto tuning for every configuration.
        self.autoTuner = None
        # The two detectors are complementary and stack: the gate decides whether this frame
        # needs the model at all, the tile path then decides which tiles of that frame need it.
        # Until now `not self.tileReuse` here made them alternatives, which is why every tile
        # measurement was taken against an ungated render.
        if temporal_reuse and self.upscaleModel and not self.interpolateModel and self.backend in ("pytorch", "tensorrt"):
            from .utils.TemporalReuse import ReferenceFrameGate
            configured_stat = str(temporal_reuse_statistic)
            # "auto" starts on mean_abs and switches once at settle; every other configured
            # statistic builds exactly the gate it always did. --no_temporal_reuse_auto with
            # "auto" resolves straight to mean_abs.
            want_auto_stat, gate_stat = _reuse_statistic_policy(configured_stat,
                                                                temporal_reuse_auto)
            self.temporalReuse = ReferenceFrameGate(
                threshold=temporal_reuse_threshold,
                max_chain=temporal_reuse_max_chain,
                pixel_veto=temporal_reuse_pixel_veto or None,
                statistic=gate_stat,
                max_block_mean=temporal_reuse_max_block_mean,
            )
            if self.temporalReuseCorrection:
                from .utils.TemporalCorrection import ReferenceFrameCorrector
                self.temporalCorrection = ReferenceFrameCorrector()
                log("Reference-frame reuse: the correction is ON (frequency split, recursive base, "
                    f"alpha {self.temporalCorrection.alpha:g} on flat static blocks)")
            log(f"Reference-frame reuse enabled (threshold {temporal_reuse_threshold}/255, "
                f"statistic {configured_stat}, "
                f"max chain {temporal_reuse_max_chain}, pixel veto {temporal_reuse_pixel_veto})")
            self.autoTuner = None
            # The tuner works in LEVELS and writes its choice into `threshold`. With a share statistic
            # that write is a unit mismatch, and it fails OPEN: a chosen 3.0 becomes "3% of pixels",
            # which is never exceeded, so every frame is reused and the defect comes back. Measured
            # 2026-11-18: threshold 0.07 overwritten by 3.0, reuse 89/122. Refuse the combination
            # instead of converting silently.
            # `coarse` is in the same unit as `mean_abs` (8-bit levels on a block grid), so the tuner's
            # write is legal there; `channel_max_share` is in percent and is the only ratio statistic.
            if temporal_reuse_auto and configured_stat not in ("mean_abs", "coarse", "auto"):
                log(f"auto gate: DISABLED - it tunes a threshold in 8-bit levels and the gate is "
                    f"measuring {configured_stat} (a share); writing one into the other "
                    f"fails open. Pass --no_temporal_reuse_auto and a threshold in the statistic's "
                    f"own unit.")
                temporal_reuse_auto = False
            if want_auto_stat and not temporal_reuse_auto:
                log("auto gate: statistic 'auto' needs auto tuning to compare mean_abs and coarse; "
                    "falling back to mean_abs with the configured threshold")
            elif want_auto_stat:
                from .utils.TemporalReuse import AutoGateTuner
                best = getattr(self, "qualityPreset", "fast") == "best"
                common = dict(
                    seed=float(temporal_reuse_threshold),
                    budget=2.0,
                    fallback="off" if best else "strictest",
                    chain_policy="certified" if best else "max",
                    # Certify with the acceptance statistic each candidate is judged by, on the
                    # same forced-render calibration frames. Both tuners share budget, clamp,
                    # candidates, accept_bar and preset policy; auto_settle=False lets the driver
                    # settle both at one shared frame index.
                    certify_on="acceptance",
                    auto_settle=False,
                )
                self._calib_gates = {
                    "mean_abs": self.temporalReuse,
                    "coarse": ReferenceFrameGate(
                        threshold=temporal_reuse_threshold,
                        max_chain=temporal_reuse_max_chain,
                        pixel_veto=temporal_reuse_pixel_veto or None,
                        statistic="coarse",
                        max_block_mean=temporal_reuse_max_block_mean,
                    ),
                }
                # The noise-floor guard stays on mean_abs (where it was calibrated) and off for
                # coarse (its premise is the grain the low-pass removes); coarse filters trivial
                # frames while mean_abs keeps the unfiltered population, as in the shipped wiring.
                self._calib_tuners = {
                    "mean_abs": AutoGateTuner(noise_floor_refuse=1.5, min_informative=None, **common),
                    "coarse": AutoGateTuner(noise_floor_refuse=None, min_informative=2.0, **common),
                }
                self.autoTuner = self._calib_tuners["mean_abs"]
                self._auto_statistic_dual = True
                self._auto_mode = "dual"
                self._calib_settle_at = max(t.calibration_window
                                            for t in self._calib_tuners.values())
                from .utils.CalibrationSampling import CalibrationCoverage, CalibrationSamplingConfig
                self._calib_sampling_config = _calibration_stream_config(
                    CalibrationSamplingConfig())
                self._calib_coverage = CalibrationCoverage(self._calib_sampling_config)
                self._calib_prev_luma = None
                self._calib_sampling_summary = None
                self._calib_luma_fallbacks = 0
                self._calib_tuner_common_kwargs = dict(common)
                log(f"auto gate: comparing mean_abs and coarse on the same forced-render calibration "
                    f"frames (one settle after {self._calib_settle_at} shared frames, eligibility filter "
                    f"with {self._calib_sampling_config.max_observed} observed-frame patience, "
                    f"no extra model calls)")
            elif temporal_reuse_auto:
                from .utils.TemporalReuse import AutoGateTuner
                # "best" asks the tuner to prove the error budget or refuse to reuse at all,
                # and holds it to a tighter budget; "fast" accepts the least aggressive
                # candidate when nothing proves out. Measured on the film clip the difference
                # is 18.1% reuse with a worst frame at 39.8 dB against no reuse at all.
                # Both presets hold the tuner to the same 2-level budget: 1.0 was too tight
                # and made "best" disable the gate even on clean anime (measured: 18.1 s
                # against 7.65 s, with the gate doing nothing). What separates them is the
                # fallback, i.e. exactly the content that cannot be certified.
                best = getattr(self, "qualityPreset", "fast") == "best"
                self.autoTuner = AutoGateTuner(
                    seed=float(temporal_reuse_threshold),
                    budget=2.0,
                    fallback="off" if best else "strictest",
                    chain_policy="certified" if best else "max",
                    # Certify with the statistic the pictures are judged by. The tuner collects
                    # acceptance samples from the same forced-render calibration frames
                    # (`_calibrate_gate` -> `autoTuner.add(lr, hr, accept)`), and with the default
                    # "proxy" it then decided on the block-mean budget instead: measured
                    # 2026-11-20 on a stabilised source, the proxy certified threshold 4 / chain 4
                    # and the render came out 0.81% of pixels over the 0.1% bar. Every false
                    # "price of quality" in the ledger is that mismatch; when no samples arrive
                    # (int8 packed payload) `_uses_acceptance` still falls back to the proxy.
                    certify_on="acceptance",
                    # The noise-floor guard's premise - a 32 px block mean cannot separate grain from
                    # motion - is what the coarse statistic removes by construction. With it on, the
                    # coarse statistic's floor (a low-pass level, measured ~3 on the denoised film
                    # film) would read as "grainy material" against a limit measured at the pixel
                    # scale, and refuse material the acceptance certifier bounds at the same scale the
                    # decision is taken at. The guard stays for mean_abs, where it was calibrated.
                    noise_floor_refuse=(None if configured_stat == "coarse" else 1.5),
                    # The coarse statistic decides on the drawing, so a frame that did not change at all says
                    # nothing about which threshold is right - and a film that opens on black used to spend its
                    # whole calibration there. 2.0 is the narrowest candidate: anything below it is reused whatever
                    # the tuner picks. The `mean_abs` path keeps the old, unfiltered sample: its noise-floor guard
                    # was calibrated on it.
                    min_informative=(2.0 if configured_stat == "coarse" else None),
                )
                if configured_stat == "coarse":
                    log("auto gate: the noise-floor guard is off for the coarse statistic (its premise is "
                        "the grain the low-pass removes); the acceptance certifier still bounds the picture, "
                        "at the same scale as the decision")
                log("auto gate tuning: the threshold will be chosen from the first rendered "
                    "frames (LR delta vs the real HR delta they cause)")

        # W3 seam: one owner for the gate, corrector and cached final picture. The three Render
        # attributes above are views on it, so W1's dual calibration switch and the tuner's
        # "reuse OFF" choice update the controller without a second copy of the state.
        self._reuseController = FrameReuseController(
            self.temporalReuse, self.temporalCorrection,
            warp=self.temporalReuseWarp, render=self,
        )

        # Pooled pinned output payload: the writer gets a view on a pinned host buffer instead
        # of a fresh per-frame .tobytes() copy. A pooled payload is single-use, so it cannot
        # coexist with temporal reuse (which re-emits the remembered Frame).
        # Pooled pinned output: ON by default since 2026-12-07, gated. The earlier attempt was wired as the
        # worker specified and came out 12.6 dB against the reference, because slots were rewritten before
        # ffmpeg had the bytes; the pool now carries a semaphore permit per slot and the writer releases after
        # `stdin.write()` returns (utils.Frame.PinnedSlotPool, FFmpegBuffers.release_payload).
        # The A/B that decided it: the pack line falls 3.76 -> 0.38 ms and the loop 38.57 -> 33.78 ms/frame
        # (three interleaved rounds, `harness/docs/wsp/verified/frame-pack-queue.txt`, PQ007-PQ016), and the
        # PICTURE was checked the way it has to be - a lossless render pair with DECODED frames compared - on
        # every payload producer the ring can serve: the int8 yuv tail, the 10-bit packer, the RGB conversion
        # under HDR, and tile reuse; 0 differing frames of 96 on each (PQ017-PQ022). `RVE_PACK_RING=0` reverts.
        _wants_ring = str(os.environ.get("RVE_PACK_RING", "1")).lower() in ("1", "true", "yes")
        # THREE things must hold, and the two that are not the env flag are the ones that cost a picture:
        #   * no temporal reuse - it re-emits the remembered Frame, and a pooled payload is single-use (Frame.get_frame_bytes
        #     raises on a second emit rather than handing back whatever the slot holds now);
        #   * no PTS gaps - the CFR pad below holds the PREVIOUS picture and reads it on the host, which the pool fills
        #     asynchronously; a ring that runs where the pad fires writes a picture that exists in no source frame
        #     (2 of 102 frames, 2 of them CFR-padded, measured 2026-12-07);
        #   * the env flag itself.
        self._source_has_gaps = self._source_gap_verdict()      # True / False / None (unknown), probed once
        self.pooled_output = (_wants_ring and not getattr(self, "temporalReuse", None)
                              and self._source_has_gaps is False)
        if _wants_ring:
            log("pack ring: %s (RVE_PACK_RING=%s, temporal reuse %s, source PTS gaps %s)"
                % ("ON" if self.pooled_output else "OFF", _wants_ring,
                   getattr(self, "temporalReuse", None) is not None, self._source_has_gaps))
        # INPUT UPLOAD OVERLAP. The per-frame "upload" span is 1.9 ms: 1.0 of pageable H2D at its link floor and
        # 0.75 of six elementwise/transpose kernels (`frame-upload.txt`, UP01-UP04). None of that can start earlier on
        # the render thread, because `torch.frombuffer(...).to(device)` blocks the host. So the frame AFTER the current
        # one is taken from the reader queue here, converted on a prefetch thread, and used on the next iteration -
        # by then the tensor is cached on the Frame and the render thread only pays the clone. Order is preserved
        # because the held frame is the queue's next item, not a guess.
        # ON by default since 2026-12-08: it is worth 1.99 ms/frame (35.83 -> 33.84) and the lossless decoded-frame
        # pairs are identical on BOTH payload paths (8-bit yuv444p and 10-bit yuv420p10le, logs/upload/ordered/).
        # It was off for a day because the first version corrupted one frame in ~96: the body reuses its buffers across
        # frames and the previous frame's asynchronous payload copy was never ordered against it - the 1.9 ms host
        # stall this change removes had been doing that job. The wait before the body (see the `_prev_payload_event`
        # block below) is what replaced it. RVE_UPLOAD_OVERLAP=0 reverts.
        self.upload_overlap = str(os.environ.get("RVE_UPLOAD_OVERLAP", "1")).lower() in ("1", "true", "yes")
        self._held_frame = None
        self._held_end = False
        self._prev_payload_event = None      # the last frame's pooled-slot copy, awaited before the next body
        # `_held_end`: the reader's END sentinel was consumed by a prefetch
        if self.upload_overlap:
            self._up_in = queue.Queue(maxsize=1)
            self._up_thread = Thread(target=self._upload_worker, name="upload-prefetch", daemon=True)
            self._up_thread.start()
            log("upload overlap: ON (the next frame is converted on a prefetch thread, off the render thread)")
        self._hr_grid_prev = None
        # the gate stores only its LR reference; the HR frame we may re-emit lives here
        self._lastRenderedFrame = None

        # The render body is wrapped (utils.Util.guard_render_thread): an exception here used to kill
        # only this thread, leaving the reader/writer threads blocked on a queue nobody feeds - a live
        # process at 0 FPS, `Status: Rendering` forever and no error anywhere (2026-11-22). The
        # wrapper logs one `RENDER FAILED: <type>: <msg>` line plus the traceback and exits non-zero
        # at once, so the GUI's stdout loop ends the job and shows the failure.
        self.renderThread = Thread(
            target=guard_render_thread,
            args=(self.render,),
            kwargs={"path": "RenderVideo.render"},
            name="render",
        )
        # Guarded like the render loop: a raising reader or writer leaves the process ALIVE with the pipe wedged - the
        # GUI then polls a live backend at 0 FPS forever (the 2026-11-22 "render that never ends"). The guard exits the
        # process non-zero in the same call and names the thread in its one summary line.
        # `ffmpegReadThread` was already started by `readBuffer.start_reader_thread()` before the
        # engine build so the child's stdout pipe drains during model preparation.
        self.ffmpegWriteThread = Thread(
            target=guard_render_thread,
            args=(self._run_writer,),
            kwargs={"path": "FFmpegWrite.write_out_frames"},
            name="writer",
        )
        self.sharedMemoryThread = Thread(
            target=self.informationHandler.writeOutInformation
        )

        self.sharedMemoryThread.start()
        self.ffmpegWriteThread.start()
        self.renderThread.start()
        log(f"phase: backend init {(_perf_counter() - _t_init) * 1000.0:.0f} ms "
            f"(backend {self.backend}, device {self.device}, precision {self.precision}); "
            f"{process_uptime():.2f} s since process start (Util import)")

        if output_to_mpv:
            MPVOut = MPVOutput(self.writeBuffer, width=self.width*self.upscaleTimes, height=self.height*self.upscaleTimes,fps=self.fps*self.interpolateFactor, outputFrameChunkSize=self.outputFrameChunkSize,
                               log_file=self._mpv_log_file)
            MPVoutThread = Thread(target=MPVOut.write_out_frames)
            MPVoutThread.start()

    def write_bytes_to_cv2_frame_debug(self, frame):
        # Convert the byte array to a numpy array
        frame_array = np.frombuffer(frame, dtype=np.uint8)
        # Reshape the array to the correct dimensions
        frame_array = frame_array.reshape((self.height, self.width, 3))
        # Convert the BGR image to RGB
        frame_array = cv2.cvtColor(frame_array, cv2.COLOR_BGR2RGB)
        cv2.imwrite("frame.jpg", frame_array)

    def _source_gap_verdict(self):
        """True when the source's packet timestamps jump, False when they do not, None when it cannot be told.

        Two consumers: the pack ring (which cannot run where the CFR pad fires) and the pad itself, whose held-picture
        copy is a 12.44 MB host copy PER FRAME - 1.42 ms of the frame - and is pure waste on a source that never gaps.
        """
        try:
            import sys as _sys, os as _os
            _root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
            for _p in (_root, _os.path.join(_root, "rve_backend"), _os.path.join(_root, "rve_backend", "utils")):
                if _p not in _sys.path:
                    _sys.path.insert(0, _p)
            from MediaCount import source_has_pts_gaps
        except Exception:
            return None
        return source_has_pts_gaps(self._probe_ffmpeg_path(), getattr(self, "inputFile", None))

    def _ring_source_is_safe(self) -> bool:
        """Whether this source can carry a pooled payload: it must have no PTS gaps for the CFR pad to fire.

        The probe is only paid when the ring is asked for (the default is off), and it fails CLOSED: no answer means
        no ring. MediaCount sorts the packet timestamps first - the packet list is in decode order, so differencing it
        directly reports 219 "gaps" on a file whose sorted steps are a uniform 0.042 s.
        """
        if not getattr(self, "stamped_frames", False):
            self._ring_gaps = False                      # no pad path at all, so nothing to protect
            return True
        try:
            import sys as _sys, os as _os
            _root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
            for _p in (_root, _os.path.join(_root, "rve_backend"), _os.path.join(_root, "rve_backend", "utils")):
                if _p not in _sys.path:
                    _sys.path.insert(0, _p)
            from MediaCount import source_has_pts_gaps
        except Exception:
            self._ring_gaps = "unavailable"
            return False
        verdict = source_has_pts_gaps(self._probe_ffmpeg_path(), getattr(self, "inputFile", None))
        self._ring_gaps = "unknown" if verdict is None else verdict
        return verdict is False

    def _upload_worker(self) -> None:
        """Convert frames off the render thread. `get_frame_tensor()` blocks the caller on the pageable H2D, so the
        only way to overlap it is to let a different thread pay it while the render thread runs the previous body."""
        while True:
            frame = self._up_in.get()
            if frame is None:
                return
            try:
                tensor = frame.get_frame_tensor()          # builds and clones on this thread's stream
                if frame._tensor is not None and torch.cuda.is_available():
                    event = torch.cuda.Event()
                    event.record()
                    frame._prefetch_ready = (tensor, event)
            except Exception:
                frame._prefetch_ready = None      # a failed prefetch is not fatal: the render thread redoes it

    def _start_upload_prefetch(self) -> None:
        """Hand the reader queue's NEXT frame to the prefetch thread, keeping it for the next iteration."""
        if not self.upload_overlap or self._held_frame is not None or self._held_end:
            return
        try:
            nxt = self.readBuffer.readQueue.get_nowait()
        except queue.Empty:
            return
        except Exception:
            return
        if nxt is None:
            # the reader's END sentinel: remember it instead of dropping it, or the loop waits for a frame that
            # will never come (the sentinel is the only "no more frames" signal the queue carries)
            self._held_end = True
            return
        self._held_frame = nxt
        try:
            self._up_in.put_nowait(nxt)
        except queue.Full:
            pass

    def _take_frame(self):
        """The next frame in reading order, with the previous iteration's prefetch already applied."""
        if self._held_end:
            self._held_end = False
            return None                    # deliver the END once, in its proper place in the order
        held, self._held_frame = self._held_frame, None
        frame = held if held is not None else self.readBuffer.get()
        if frame is not None:
            self._start_upload_prefetch()
        return frame

    def _probe_ffmpeg_path(self) -> str:
        """ffmpeg for the probe: the app's bundled one when it is there, else PATH."""
        import os as _os
        candidates = [getattr(self, "ffmpegPath", None), "./bin/ffmpeg", "bin/ffmpeg"]
        for candidate in candidates:
            if candidate and _os.path.exists(candidate):
                return candidate
        return "ffmpeg"

    def _probe_tile_reuse(self, ffmpeg_path):
        """Ask the source whether tiles pay, before an engine is built for them.

        The engine shape follows the verdict (a tile engine is built for the tile window, not
        for the frame), so this has to happen before the upscaler exists. The probe replays
        the gate's and the tile path's own statistics on a handful of decoded frames and
        returns "would tiles be cheaper than one full-frame call" - see
        `utils/TileProbe.py` for why that question is answerable from a sample.
        """
        try:
            from .utils.TileProbe import probe
            result = probe(
                self.inputFile,
                width=int(self.width),
                height=int(self.height),
                tile_size=int(getattr(self, "tileReuseSize", 512)),
                halo=int(self.tileReusePad),
                ffmpeg_path=ffmpeg_path,
                gate_threshold=float(getattr(self, "temporalReuseThreshold", 5.0)),
                tile_threshold=float(getattr(self, "tileReuseThreshold", 0.35)),
                gate_max_chain=int(getattr(self, "temporalReuseMaxChain", 4)),
                tile_max_chain=int(getattr(self, "tileReuseMaxChain", 2)),
            )
            log(result.stats())
            if not result.use_tiles:
                log(f"  {result.reason}")
            return result
        except Exception as error:  # a probe failure must never cost the render
            log(f"tile probe failed ({error}); leaving tile reuse off")
            return None

    def _int8_probe_skip_reason(self) -> str:
        """Why the Compact-only int8 probe must not run for THIS render, or ``""``.

        Two cases never needed the probe and used to pay for it anyway:
        * the resolved verdict is forced ``fp16`` (the Best preset, or an explicit fp16 request):
          the int8 body will not be built, so its calibration frames are unused;
        * the selected model is not a Compact architecture (SPAN et al have no ``body`` module):
          the probe decoded frames only to fail in ``compact_shape`` and closed ffmpeg's
          rawvideo pipe early, which printed "Broken pipe" on the 2026-12-22 SPAN render.
        """
        forced = str(getattr(self, "int8Fit", "auto") or "auto").lower()
        if forced == "fp16":
            return "verdict forced fp16 (Best preset) - the int8 body will not run"
        upscaler = getattr(self, "upscaleOption", None)
        wrapper = getattr(upscaler, "upscale_model_wrapper", None)
        if wrapper is not None:
            try:
                arch = str(wrapper.get_arch_name() or "")
            except Exception:  # noqa: BLE001 - a probe guard must not cost the render
                arch = ""
            try:
                model = wrapper.get_model()
            except Exception:  # noqa: BLE001
                model = None
            if model is not None and not hasattr(model, "body"):
                return f"{arch or 'this model'} is not a Compact int8-body model"
            if arch and "compact" not in arch.lower():
                return f"{arch} is not a Compact int8-body model"
        return ""

    def _probe_int8_fit(self, certify: bool = True):
        """Ask the source for the body's calibration, and (opt-in) for a picture verdict.

        The calibration is the part the body cannot run without: per-layer scales measured on THIS video.
        The verdict is not taken on the shipped path any more - a forced `int8Fit` (which is what the Fast
        preset sets) overwrites it, and its pair set moved with the configuration, so its percentages are
        not evidence (2026-11-19; `harness/docs/wsp/verified/int8-wall-ab.txt` and the queue row
        `rve-int8-probe-population-2026-11-18`). Callers that force the verdict pass `certify=False` and
        save the reference forwards.
        """
        try:
            from .utils.Int8Probe import probe
            # The pair filter must be the gate's own variable and threshold, or the probe certifies a
            # population the render never serves (it used mean(R,G,B) at 5.0 while the gate's tuner
            # clamps to (2.0, 4.0) in levels).
            gate_stat = self._effective_reuse_statistic()
            result = probe(
                self.inputFile,
                model_path=self.upscaleModel,
                width=int(self.width),
                height=int(self.height),
                bar=float(getattr(self, "int8FitBar", 0.1)),
                gate_threshold=float(getattr(self, "temporalReuseThreshold", 5.0)),
                filter_statistic=("channel_max_share" if gate_stat == "channel_max_share"
                                  else "block_mean"),
                # the fp16 side of every composition number must be the engine the render falls back
                # to, not a torch model: measured on sample the two differ by 0.044% -> 0.081% in the
                # own defect and 0.168% -> 0.216% at depth 2.
                engine_ref=getattr(self, "upscaleOption", None),
                certify=certify,
                ffmpeg_path=self._probe_ffmpeg_path(),
            )
            log(result.stats())
            if certify and not result.use_int8:
                log(f"  {result.reason}")
            # hand the decoded calibration frames to the body: they are what makes its grids cover the video
            self.int8Frames = getattr(result, "frames", None)
            verdict = "int8" if result.use_int8 else "fp16"
            if certify and verdict == "int8" and not self._int8_body_serves_this_render():
                # true only when the gate is ON: it renders tiles, and the body is wired into the
                # whole-frame path only. With the gate off the body DOES run, and the old message here
                # said "fp16 engine runs" in exactly that case - a log line contradicting the render.
                log("int8 body: the probe admits this video, but this render takes the TILE path (a tile "
                    "upscaler exists or `tilesize` is set) and the body is wired into the whole-frame "
                    "branch only - against the tiled engine the body loses (56.8 vs 35.85 ms at 1080p), "
                    "so the fp16 engine runs")
            return verdict
        except Exception as error:  # a probe failure must never cost the render
            log(f"int8 probe failed ({error}); staying on the fp16 engine")
            return "fp16"

    def _int8_body_serves_this_render(self) -> bool:
        """Whether THIS render takes the whole-frame branch the int8 body is wired into.

        `Upscaler.tile_upscale` (`upscale_torch.py:575-586`) is the one place that decides: a tile
        upscaler wins first, and the whole-frame branch reaches the body only at `tilesize == 0`. So ask
        exactly that. The old test - "a gate object exists" - was a proxy for it, and a proxy is how a
        log line names the wrong cause: the gate USUALLY turns tiling on, but the two facts are distinct
        and the render is the authority (measured 2026-12-13: a render with the gate on reported the body
        as excluded "because the gate renders tiles" without ever asking the upscaler).
        """
        upscaler = getattr(self, "upscaleOption", None)
        if upscaler is None:
            return False
        if getattr(upscaler, "tile_upscaler", None) is not None:
            return False
        return int(getattr(upscaler, "tilesize", 0) or 0) == 0

    def _effective_reuse_statistic(self) -> str:
        """The statistic the live gate actually uses (configured until an auto switch at settle)."""
        return str(getattr(self, "_reuse_statistic_effective",
                           getattr(self, "temporalReuseStatistic", "mean_abs")))

    def _accept_lowpass(self, rgb8, sigma):
        """The acceptance statistic's own coarse scale: the same low-pass the gate's decision is taken at.

        ``rgb8`` is stride-2 of the HR output, so ``sigma`` arrives already divided for that grid. The kernel is
        cached per (sigma, device): it is rebuilt at most once per calibration, but a 4K frame at 3 channels is
        12 MB and the padding is the allocation that matters.
        """
        import torch.nn.functional as F
        key = (round(float(sigma), 3), str(rgb8.device))
        cached = getattr(self, "_accept_kernels", None)
        if cached is None:
            cached = self._accept_kernels = {}
        if key not in cached:
            radius = max(1, int(3.0 * sigma + 0.5))
            x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=rgb8.device)
            k = torch.exp(-(x * x) / (2.0 * sigma * sigma))
            cached[key] = ((k / k.sum()), radius)
        kernel, radius = cached[key]
        channels = int(rgb8.shape[1])
        horizontal = kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
        vertical = kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
        out = rgb8.float()
        out = F.conv2d(F.pad(out, (radius, radius, 0, 0), mode="replicate"), horizontal, groups=channels)
        out = F.conv2d(F.pad(out, (0, 0, radius, radius), mode="replicate"), vertical, groups=channels)
        return out.round().clamp_(0, 255)

    def _lr_history(self, lr_tensor, depth):
        """The last ``depth`` low-resolution frames, for pricing a reuse's residual (calibration only).

        Bounded on purpose: a 4K LR frame is 50 MB in fp16 and five of them would sit on the card beside the
        engine, so the budget decides how deep the acceptance certifier can look. With fewer frames than the
        chain allows, the deeper depths simply get no samples and the tuner certifies only what it could price -
        the honest degradation, and it is logged.
        """
        budget = int(getattr(self, "_lr_history_budget", 64 * 1024 * 1024))
        history = getattr(self, "_lr_hist", None)
        if history is None:
            history = self._lr_hist = []
        if lr_tensor is not None and lr_tensor.dim() == 4:
            # a clone: the reader's input buffer is reused for the next frame
            history.insert(0, lr_tensor.detach().clone())
        keep = 1
        used = 0
        for frame in history:
            used += frame.numel() * frame.element_size()
            if used > budget:
                break
            keep += 1
        keep = min(keep, max(1, int(depth) + 1), len(history))
        if len(history) > keep:
            del history[keep:]
            if not getattr(self, "_lr_history_trimmed", False):
                self._lr_history_trimmed = True
                log(f"auto gate: the acceptance certifier keeps {keep - 1} LR frames "
                    f"({budget // (1024 * 1024)} MB budget), so it can price reuses up to "
                    f"{keep - 1} frames deep; deeper chains are not certified on this resolution")
        return history

    def _accept_shift(self, rgb8, dx, dy):
        """Move a sample by ``(dx, dy)`` grid pixels: the geometry a reuse would apply.

        Takes either an 8-bit levels tensor (the HR output) or an LR frame in [0, 1], so it must NOT round: an
        LR frame rounded to integers is a binary picture, and the residual taken against it read as a 99.6%
        difference on every depth the first time this ran.
        """
        import torch.nn.functional as F
        if abs(dx) < 1e-3 and abs(dy) < 1e-3:
            return rgb8
        h, w = int(rgb8.shape[-2]), int(rgb8.shape[-1])
        ys = torch.arange(h, dtype=torch.float32, device=rgb8.device) - dy
        xs = torch.arange(w, dtype=torch.float32, device=rgb8.device) - dx
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack(((gx / max(1, w - 1)) * 2.0 - 1.0,
                            (gy / max(1, h - 1)) * 2.0 - 1.0), dim=-1).unsqueeze(0)
        return F.grid_sample(rgb8.float(), grid, mode="bilinear", padding_mode="border",
                             align_corners=True)

    def _calib_luma_to_numpy(self, luma):
        """Coerce the calibration frame's luma to a 2-D float64 Y array in 0..255.

        The render path hands over a torch tensor (``.detach().float().cpu().numpy()``);
        stub objects and numpy arrays are accepted too. Anything unusable raises, and the
        caller fails open rather than stalling or crashing the render.
        """
        import numpy as np
        arr = luma
        if hasattr(arr, "detach"):
            arr = arr.detach()
        if hasattr(arr, "float"):
            arr = arr.float()
        if hasattr(arr, "cpu"):
            arr = arr.cpu()
        if hasattr(arr, "numpy"):
            arr = arr.numpy()
        arr = np.squeeze(np.asarray(arr, dtype=np.float64))
        if arr.ndim != 2 or arr.size == 0 or not np.isfinite(arr).all():
            raise ValueError(f"unusable calibration luma shape {tuple(arr.shape)}")
        if arr.max() <= 1.5:
            # Model output is (1,3,H,W) float 0..1 before the host pack clamps it. fp16 can
            # overshoot 1.0 or dip below 0.0 (observed on real probe frames), which made the
            # old `min >= 0 and max <= 1.0` check skip scaling and fed 0..1 luma into the
            # 0..255 thresholds: every frame looked dark and flat and calibration refused.
            arr = np.clip(arr, 0.0, 1.0) * 255.0
        return arr

    def _calib_observe_unusable_luma(self):
        """Count one fail-open observation when the calibration luma cannot be read.

        V3 finding: returning ``None`` without calling ``coverage.observe`` meant a persistent
        unusable luma never advanced ``coverage.observed`` to ``max_observed``, so dual auto
        calibration stayed unsettled for the entire render. Fail open on eligibility, but
        still spend one frame of bounded patience.
        """
        coverage = getattr(self, "_calib_coverage", None)
        if coverage is None:
            return
        from .utils.CalibrationSampling import FrameQuality
        self._calib_prev_luma = None
        coverage.observe(FrameQuality(eligible=True, dark=False, fade=False, flat=False,
                                      titles=False, reasons=(), metrics={}))

    def _calib_sample_frame(self, luma):
        """W3 streaming eligibility filter/coverage for auto calibration (dual or downgraded mean).

        Returns True for an eligible frame, False for a rejected one (the caller must not
        feed it to a tuner and must reset cross-frame calibration histories), and None when
        sampling is inactive or the luma could not be read (fail open: treat as eligible,
        but still count the observation so bounded patience cannot hang).
        """
        coverage = getattr(self, "_calib_coverage", None)
        config = getattr(self, "_calib_sampling_config", None)
        if coverage is None or config is None:
            return None
        from .utils.CalibrationSampling import assess_calibration_frame
        if luma is None:
            self._calib_observe_unusable_luma()
            return None
        try:
            y = self._calib_luma_to_numpy(luma)
            previous_y = getattr(self, "_calib_prev_luma", None)
            if previous_y is not None and previous_y.shape != y.shape:
                previous_y = None
            quality = assess_calibration_frame(y, previous_y, config)
        except Exception as exc:
            self._calib_luma_fallbacks = getattr(self, "_calib_luma_fallbacks", 0) + 1
            if self._calib_luma_fallbacks == 1:
                log(f"auto gate: calibration luma unavailable ({exc}); treating frames as eligible")
            self._calib_observe_unusable_luma()
            return None
        # Every observed frame updates the fade reference, including rejected ones; only
        # calibration init/reset clears it.
        self._calib_prev_luma = y
        try:
            scene_cut = bool(getattr(self.temporalReuse, "last_scene_cut", False))
        except Exception:
            scene_cut = False
        return coverage.observe(quality, scene_cut=scene_cut)

    def _calib_reset_histories(self):
        """Drop cross-frame calibration buffers so a rejected gap is never priced by a later sample."""
        for name in ("_hr_history", "_hr_rgb8", "_lr_hist", "_hr_shift_steps",
                     "_accept_pixel", "_accept_emitted"):
            if hasattr(self, name):
                delattr(self, name)
        self._hr_grid_prev = None

    def _snapshot_calibration_sampling(self, *, fallback: bool = False, reason=None):
        """JSON-safe summary of the streaming sampling filter, kept for report/log after release."""
        coverage = getattr(self, "_calib_coverage", None)
        if coverage is None:
            return getattr(self, "_calib_sampling_summary", None)
        summary = coverage.summary()
        quality = summary.pop("last_quality", None)
        summary["last_quality"] = (
            None if quality is None else {
                "eligible": bool(quality.eligible),
                "reasons": list(quality.reasons),
                "metrics": dict(quality.metrics),
            })
        summary["skipped_by_reason"] = dict(summary.get("reason_counts", {}))
        summary["fallback"] = bool(fallback)
        summary["fallback_reason"] = reason
        summary["luma_fallbacks"] = int(getattr(self, "_calib_luma_fallbacks", 0))
        summary["packed_rgb_fallbacks"] = int(getattr(self, "_calib_packed_rgb_fallbacks", 0))
        self._calib_sampling_summary = summary
        return summary

    def _log_calibration_sampling_summary(self, *, fallback: bool = False, reason=None):
        """Emit the one settle/fallback summary line and freeze the summary for the report."""
        summary = self._snapshot_calibration_sampling(fallback=fallback, reason=reason)
        if summary is None:
            return
        log(f"auto gate: calibration sampling summary (accepted {summary['accepted']}/observed "
            f"{summary['observed']}, distinct_shots {summary['distinct_shots']}, "
            f"skipped {summary['skipped_by_reason']}, fallback {summary['fallback']}"
            + (f": {reason}" if reason else "") + ")")
        self._log_pre_scan_summary()

    def _fallback_auto_dual_without_samples(self, reason: str):
        """Patience exhausted with zero eligible samples: settle on the existing mean_abs fallback."""
        self._log_calibration_sampling_summary(fallback=True, reason=reason)
        self._disable_auto_selection(reason)
        self._auto_selected_statistic = "mean_abs"
        mean_tuner = self.autoTuner
        if mean_tuner is not None:
            # An unsettled tuner would leave `calibrating` True for the rest of the render.
            mean_tuner.settle()
        self._apply_auto_gate_choice()
        self._release_auto_calibration()

    def _calib_resolve_patience_if_exhausted(self) -> bool:
        """At config.max_observed without enough eligible samples, settle or fall back once."""
        coverage = getattr(self, "_calib_coverage", None)
        config = getattr(self, "_calib_sampling_config", None)
        if coverage is None or config is None or not coverage.fallback_allowed():
            return False
        if getattr(self, "_auto_statistic_dual", False):
            if coverage.accepted > 0:
                # Too few eligible samples for the normal window, but some exist: settle both
                # tuners on what arrived and use the existing selection/apply path.
                self._calibrate_dual((), (), (), patience_exhausted=True)
                self._apply_auto_gate_choice()
                self._release_auto_calibration()
            else:
                self._fallback_auto_dual_without_samples(
                    "no eligible calibration samples within max_observed")
            return True
        # Downgraded mean mode: the eligibility filter is still active, so with no eligible
        # samples the mean tuner never reaches its own window. Settle/apply the preset policy
        # (best: reuse OFF; fast: strictest) and release buffers once, after settlement.
        tuner = getattr(self, "autoTuner", None)
        if tuner is None or tuner.ready:
            return False
        reason = "no eligible calibration samples within max_observed"
        self._log_calibration_sampling_summary(fallback=True, reason=reason)
        tuner.settle()
        self._apply_auto_gate_choice()
        self._release_auto_calibration()
        return True

    # -- W4 bounded LR-guided pre-scan ---------------------------------------------------------
    def _pre_scan_info(self):
        """One JSON-safe record of the pre-scan attempt, kept for the log and run report."""
        info = getattr(self, "_calib_pre_scan", None)
        if info is None:
            info = {
                "enabled": False,
                "attempted": False,
                "reason": "not_attempted",
                "burst_frames": None,
                "bursts": 0,
                "positions_s": [],
                "probe_frames": 0,
                "budget_s": None,
                "model_seconds_per_frame": None,
                "estimated_render_s": None,
                "model_frames_used": 0,
                "lr_share": None,
                "candidates": None,
                "winner": None,
                "fallback_used": True,
                "logged": False,
            }
            self._calib_pre_scan = info
        return info

    def _calib_pre_scan_model_seconds_per_frame(self):
        """Measured model-frame time, or None when it cannot be established reliably.

        Never assumes a fixed frame time: the running engine's own last_model_ms /
        last_inference_ms or the render profile is used. An explicit internal override
        (``_calib_model_seconds_per_frame``) is allowed for measurement drivers.
        With restoration active, those upscale-only shortcuts never describe the full
        chain the pre-scan runs, so return None to force a full-chain probe measurement.
        """
        override = getattr(self, "_calib_model_seconds_per_frame", None)
        if override is not None:
            try:
                value = float(override)
                if 0.0 < value < 10.0:
                    return value
            except (TypeError, ValueError):
                pass
        if getattr(self, "extraRestorationModels", None):
            return None
        up = getattr(self, "upscaleOption", None)
        if up is not None:
            for key in ("last_model_ms", "last_inference_ms"):
                try:
                    value = float(getattr(up, key, 0.0) or 0.0) / 1000.0
                    if 0.0 < value < 10.0:
                        return value
                except (TypeError, ValueError):
                    pass
        prof = getattr(self, "_profile", None)
        if isinstance(prof, Mapping) and int(prof.get("frames", 0) or 0) >= 8:
            for key in ("model", "infer"):
                try:
                    value = float(prof.get(key, 0.0) or 0.0) / int(prof["frames"])
                    if 0.0 < value < 10.0:
                        return value
                except (TypeError, ValueError, ZeroDivisionError):
                    pass
        return None

    def _plan_calibration_pre_scan(self):
        """Return ``(ProbePlan | None, reason)`` using source info and a measured model cost."""
        from .utils.CalibrationProbes import plan_calibration_probes

        info = self._pre_scan_info()
        info["attempted"] = True
        if not getattr(self, "_calib_pre_scan_enabled", True):
            return None, "disabled"
        # With restoration active, the pre-scan applies the full restoration -> upscale chain to
        # probe frames and prices the plan from full-chain timing, matching the render gate's LR
        # domain. Explicit disable and source/budget checks still apply unchanged.
        source = getattr(self, "inputFile", None)
        if not source or not os.path.isfile(str(source)):
            return None, "non_seekable_source"
        fps = float(getattr(self, "fps", 0.0) or 0.0)
        frame_count = int(getattr(self, "totalOutputFrames", 0) or 0)
        if fps <= 0.0 or frame_count <= 0:
            return None, "model_time_unavailable"
        if frame_count / fps < _CALIB_PRESCAN_MIN_DURATION_S:
            return None, "short_clip"
        model_s = self._calib_pre_scan_model_seconds_per_frame()
        if model_s is None:
            try:
                model_s = self._measure_calibration_probe_model_seconds()
                if model_s is not None:
                    info["model_measure_call"] = True
                    info["model_measure_frames"] = 2
            except Exception as exc:
                log(f"auto gate: pre-scan model-time measurement failed ({exc})")
                model_s = None
        info["model_seconds_per_frame"] = model_s
        if model_s is None:
            return None, "model_time_unavailable"
        estimated_render_s = frame_count * model_s
        budget_s = min(_CALIB_PRESCAN_MAX_BUDGET_S,
                       _CALIB_PRESCAN_BUDGET_FRACTION * estimated_render_s)
        info["estimated_render_s"] = round(estimated_render_s, 3)
        info["budget_s"] = round(budget_s, 3)
        burst_frames = max(5, int(getattr(self, "temporalReuseMaxChain", 4) or 0) + 1)
        try:
            plan = plan_calibration_probes(
                frame_count / fps, fps, frame_count,
                burst_frames=burst_frames,
                max_model_frames=_CALIB_PRESCAN_MAX_MODEL_FRAMES,
                min_duration_s=_CALIB_PRESCAN_MIN_DURATION_S,
                model_seconds_per_frame=model_s,
                budget_s=budget_s,
            )
        except ValueError as exc:
            return None, f"invalid_source_info: {exc}"
        # A plan that cannot buy at least the calibration sample window is not worth running:
        # fall back to streaming instead of spending a partial probe burst on too few frames.
        min_probe_frames = min(_CALIB_PRESCAN_MAX_MODEL_FRAMES,
                               max(5, int(getattr(self, "_calib_sampling_config", None).min_samples
                                          if getattr(self, "_calib_sampling_config", None) is not None else 16)))
        if plan.enabled and len(plan.bursts) * plan.burst_frames < min_probe_frames:
            info["budget_s"] = plan.budget_s
            info["model_seconds_per_frame"] = plan.model_seconds_per_frame
            return None, "budget"
        self._calib_pre_scan_plan = plan
        info["burst_frames"] = plan.burst_frames
        info["budget_s"] = plan.budget_s
        info["model_seconds_per_frame"] = plan.model_seconds_per_frame
        return (plan if plan.enabled else None), plan.reason

    def _validate_calibration_probe_bursts(self, bursts, plan):
        """Validate the injectable extractor's contract: consecutive LR/HR pairs per burst.

        A burst is ``{"indices": (i0, ...), "lr": [lr_tensor, ...], "hr": [hr_frame, ...]}``,
        where ``lr_tensor`` has the same decode/crop/range/scale as ``frame.get_frame_tensor()``
        AFTER ``extraRestorationModels`` have been applied in list order (the exact post-
        restoration LR domain the render gate consumes), and ``hr_frame`` is a model output
        usable by :meth:`_calibrate_gate` (``_tensor`` and ``_is_raw_payload()``), all from
        the SAME restoration -> ``upscaleOption``/postprocess chain.
        """
        if not bursts:
            log("auto gate: calibration probe extraction returned no bursts; "
                "falling back to streaming calibration")
            return None
        valid = []
        total_probe_frames = 0
        for burst in bursts:
            try:
                indices = tuple(int(i) for i in burst["indices"])
                total_probe_frames += len(indices)
                if total_probe_frames > int(getattr(plan, "max_model_frames", 0) or 0):
                    raise ValueError("extracted probe frames exceed plan.max_model_frames")
                lr = list(burst["lr"])
                hr = list(burst["hr"])
                if (len(indices) < 2 or len(lr) != len(indices) or len(hr) != len(indices)
                        or indices != tuple(range(indices[0], indices[0] + len(indices)))):
                    raise ValueError("a burst needs matching consecutive LR/HR frames")
                if indices[-1] >= plan.total_frames:
                    raise ValueError("probe index past the end of the source")
            except (KeyError, TypeError, ValueError) as exc:
                hint = (" (LR must be post-restoration)" if getattr(self, "extraRestorationModels", None)
                        else "")
                log(f"auto gate: calibration probe burst rejected ({exc}){hint}; "
                    "falling back to streaming calibration")
                return None
            valid.append({"indices": indices, "lr": lr, "hr": hr})
        return valid

    def _decode_probe_frames(self, position_s, count):
        """Independent ffmpeg decode of ``count`` frames from a probe position, same path args."""
        if int(count) <= 0:
            return []
        from .io.ffmpeg_read import FFmpegRead, legacy_yuv10_input_flag
        from .utils.frame import Frame
        src = getattr(self, "readBuffer", None)
        if src is None:
            raise RuntimeError("no source reader for probe decode")
        fps = float(getattr(self, "fps", 0.0) or 0.0)
        if fps <= 0.0:
            raise ValueError("fps unknown for probe decode")
        try:
            base_start = float(getattr(src, "start_time", 0.0) or 0.0)
        except (TypeError, ValueError):
            base_start = 0.0
        raw_end = getattr(src, "end_time", None)
        try:
            base_end = None if raw_end in (None, "") else float(raw_end)
        except (TypeError, ValueError):
            base_end = None
        start = base_start + max(0.0, float(position_s))
        end = start + (int(count) + 1.0) / fps + 0.25
        if base_end is not None:
            end = min(end, base_end)
        reader = FFmpegRead(
            inputFile=src.inputFile, width=src.width, height=src.height,
            start_time=start, end_time=end, borderX=src.borderX, borderY=src.borderY,
            hdr_mode=src.hdr_mode, high_bitdepth=src.high_bitdepth, backend=src.backend,
            device=src.device, gpu_id=src.gpu_id, dtype=src.dtype,
            color_space=src.color_space, color_primaries=src.color_primaries,
            color_transfer=src.color_transfer, color_range=src.color_range,
            input_pixel_format=src.input_pixel_format, ffmpeg_path=src.ffmpeg_path,
            stamp_pts=src.stamp_pts, quiet=True,
        )
        frames = []
        try:
            for _ in range(int(count)):
                chunk = reader.read_frame()
                if chunk is None:
                    break
                frame = Frame(src.backend, src.width, src.height, src.device, src.gpu_id,
                              src.hdr_mode, src.dtype, high_bitdepth=src.high_bitdepth)
                if getattr(src, "stamp_pts", False):
                    frame.pts = reader._take_pts()
                # The probe reader planned the exact pipe contract: attach its descriptor
                # rather than recomputing a boolean from bit depth/HDR flags.
                intake = getattr(reader, "intake", None)
                frame.yuv_input = intake
                frame.yuv10_input = legacy_yuv10_input_flag(intake)
                frame.set_frame_bytes(chunk)
                frames.append(frame)
        finally:
            try:
                reader.close()
            except Exception:
                pass
        if len(frames) != int(count):
            raise RuntimeError(f"decoded {len(frames)} of {int(count)} probe frames at {position_s:.3f}s")
        return frames

    def _apply_calibration_probe_restoration(self, frame):
        """Apply ``extraRestorationModels`` in list order to a safe copy of a probe frame.

        The render loop runs restoration before both the gate and upscale; probe frames are
        independently decoded, so cloning keeps the source frame reusable for warm-up/timed
        calls and never touches ``readBuffer``/``_up_in`` queues or render PTS state.
        ``Frame.clone()`` carries the explicit ``yuv_input`` descriptor (W5b) and the legacy
        ``yuv10_input`` flag; copy both explicitly as well so older probe stubs/containers keep
        the same layout contract into the first restoration model.
        """
        source = frame
        clone = getattr(frame, "clone", None)
        if callable(clone):
            try:
                frame = clone()
                if hasattr(source, "yuv_input"):
                    frame.yuv_input = source.yuv_input
                    frame.yuv_chroma_kernel = getattr(source, "yuv_chroma_kernel", "swscale")
                if hasattr(source, "yuv10_input"):
                    frame.yuv10_input = source.yuv10_input
            except Exception:
                frame = source
        for restoration in getattr(self, "extraRestorationModels", None) or ():
            frame = restoration(frame)
            if frame is None:
                raise RuntimeError("restoration model returned no output")
        return frame

    def _measure_calibration_probe_model_seconds(self):
        """Steady-state model frame time: one warm-up call, then one timed call on the frame.

        With restoration active both calls run the FULL chain (all extraRestorationModels in
        list order, then upscaleOption); a failure returns None rather than upscale-only time.
        A freshly loaded engine's first call pays kernel/module warm-up (measured 1.014 s
        cold against ~45 ms steady state); pricing the plan from that cold call made a
        4-burst plan cost >20 s and disabled the pre-scan as "budget" on a 406 s clip.
        """
        if getattr(self, "upscaleOption", None) is None:
            return None
        fps = float(getattr(self, "fps", 0.0) or 0.0)
        total = int(getattr(self, "totalOutputFrames", 0) or 0)
        if fps <= 0.0 or total <= 0:
            return None
        pos = max(0.0, (total * 0.5) / fps)
        try:
            frames = self._decode_probe_frames(pos, 1)
        except Exception:
            return None
        if not frames:
            return None
        restoration = getattr(self, "extraRestorationModels", None) or ()

        def run_chain():
            try:
                frame = (self._apply_calibration_probe_restoration(frames[0])
                         if restoration else frames[0])
                return self.upscaleOption(frame)
            except Exception:
                return None
        try:
            import torch
            sync = getattr(getattr(torch, "cuda", None), "synchronize", None)
            has_cuda = bool(torch.cuda.is_available()) if hasattr(torch, "cuda") else False
        except Exception:
            sync, has_cuda = None, False
        t0 = _perf_counter()
        out = run_chain()
        if has_cuda and callable(sync):
            try:
                sync()
            except Exception:
                pass
        dt_cold = _perf_counter() - t0
        if out is None or not (0.0 < dt_cold < 10.0):
            return None
        t0 = _perf_counter()
        out = run_chain()
        if has_cuda and callable(sync):
            try:
                sync()
            except Exception:
                pass
        dt = _perf_counter() - t0
        if out is None or not (0.0 < dt < 10.0):
            return dt_cold
        return dt

    def _probe_frame_luma(self, frame, src):
        """Best-effort 2-D luma (0..255) for an LR probe frame, without a model call.

        The scale matches the HR luma the calibration filter sees in ``_calibrate_gate``:
        10-bit SDR YUV codes /1023*255; RGB24 uses the channel mean; planar 8-bit Y is
        expanded from limited to full range. Unsupported layouts return None (no guidance).
        """
        raw = getattr(frame, "_bytes", None)
        if raw is None:
            return None
        width = int(getattr(src, "width", 0) or 0)
        height = int(getattr(src, "height", 0) or 0)
        if width <= 0 or height <= 0:
            return None
        high = bool(getattr(src, "high_bitdepth", False))
        hdr = bool(getattr(src, "hdr_mode", False))
        try:
            if hdr:
                return None
            descriptor = getattr(frame, "yuv_input", None)
            if descriptor is not None:
                depth = int(getattr(descriptor, "depth", 0) or 0)
                samples = width * height
                if depth == 10:
                    if len(raw) < samples * 2:
                        return None
                    y = np.frombuffer(raw, dtype="<u2", count=samples)
                    return y.reshape(height, width).astype(np.float32) * (255.0 / 1023.0)
                if depth == 8:
                    if len(raw) < samples:
                        return None
                    y = np.frombuffer(raw, dtype=np.uint8, count=samples)
                    y = y.reshape(height, width).astype(np.float32)
                    if str(getattr(descriptor, "range", "tv") or "tv").strip().lower() == "tv":
                        return (y - 16.0) * (255.0 / 219.0)
                    return y
                return None
            if high:
                # A high-bitdepth RGB fallback (rgb48le, 6 bytes/px) has no planar Y plane;
                # only the legacy packed yuv420p10le probe payload (3 bytes/px) is readable here.
                if len(raw) >= width * height * 6:
                    return None
                if len(raw) < width * height * 2:
                    return None
                y = np.frombuffer(raw, dtype="<u2", count=width * height)
                return y.reshape(height, width).astype(np.float32) * (255.0 / 1023.0)
            if len(raw) >= width * height * 3:
                rgb = np.frombuffer(raw, dtype=np.uint8, count=width * height * 3)
                return rgb.reshape(height, width, 3).astype(np.float32).mean(axis=2)
            if len(raw) >= width * height * 3 // 2:
                y = np.frombuffer(raw, dtype=np.uint8, count=width * height)
                return (y.reshape(height, width).astype(np.float32) - 16.0) * (255.0 / 219.0)
        except (TypeError, ValueError):
            return None
        return None

    def _prescan_worker_count(self) -> int:
        """Resolved worker count for the pre-scan's independent short probe decodes."""
        workers = getattr(self, "_calib_prescan_workers", None)
        if isinstance(workers, int) and not isinstance(workers, bool):
            return workers
        return _CALIB_PRESCAN_LR_SCAN_WORKERS

    def _has_builtin_probe_decoder(self) -> bool:
        """Whether the unmodified built-in ffmpeg probe decoder is in use."""
        decoder = getattr(self, "_decode_probe_frames", None)
        return (
            getattr(decoder, "__self__", None) is self
            and getattr(decoder, "__func__", None) is Render._decode_probe_frames
        )

    def _can_parallel_probe_decode(self) -> bool:
        """Whether independent short decodes may overlap (built-in decoder and >1 workers)."""
        return self._has_builtin_probe_decoder() and self._prescan_worker_count() > 1

    def _lr_guided_probe_plan(self, plan):
        """Replace blind probe positions with LR-eligible bursts; None keeps ``plan``.

        Decodes candidate bursts from the same source reader arguments as the HR probe
        extractor and scores each frame through the W1 eligibility filter, spending no
        model calls. With restoration active this raw source luma is used ONLY to choose
        candidate positions; final eligibility and threshold/chain certification happen
        on restored probe LR/HR in :meth:`_certify_pre_scan_probes`. Up to two deterministic
        batches are scanned; only selected starts ever reach ``upscaleOption`` in the HR
        extractor. A source whose luma layout or decode cannot be read keeps the original
        deterministic plan untouched.
        """
        from dataclasses import replace
        from .utils.CalibrationSampling import assess_calibration_frame

        config = getattr(self, "_calib_sampling_config", None)
        src = getattr(self, "readBuffer", None)
        if config is None or src is None or not getattr(plan, "enabled", False):
            return None
        fps = float(getattr(self, "fps", 0.0) or 0.0)
        total = int(getattr(self, "totalOutputFrames", 0) or 0)
        burst_frames = int(getattr(plan, "burst_frames", 0) or 0)
        target = len(getattr(plan, "bursts", ()) or ())
        if fps <= 0.0 or total <= 0 or burst_frames < 2 or target <= 0:
            return None
        max_start = max(0, total - burst_frames)
        lo = min(max(0, int(round(0.05 * total))), max_start)
        hi = min(max(lo, int(round(0.95 * total))), max_start)
        evaluated = {}
        decoded_any = False
        use_parallel = self._can_parallel_probe_decode()

        def score_one(start):
            """Decode and score one candidate burst; None when it cannot be scored."""
            if not (0 <= start <= max_start):
                return None
            try:
                frames = self._decode_probe_frames(float(start) / fps, burst_frames)
            except Exception:
                return None
            prev = None
            accepted = 0
            for frame in frames:
                y = self._probe_frame_luma(frame, src)
                if y is None:
                    return None
                try:
                    quality = assess_calibration_frame(y, prev, config)
                except (TypeError, ValueError):
                    return None
                prev = y
                if quality.eligible:
                    accepted += 1
            return accepted

        for batch in range(_CALIB_PRESCAN_LR_SCAN_BATCHES):
            starts = []
            seen = set()
            for start in _lr_scan_candidate_starts(
                    lo, hi, _CALIB_PRESCAN_LR_SCAN_BATCH, offset=batch):
                start = int(start)
                if start not in seen:
                    seen.add(start)
                    starts.append(start)
            starts = [start for start in starts if start not in evaluated]
            if use_parallel and len(starts) > 1 and len(seen) == len(starts):
                from concurrent.futures import ThreadPoolExecutor

                with ThreadPoolExecutor(max_workers=min(self._prescan_worker_count(), len(starts))) as pool:
                    results = list(pool.map(score_one, starts))
                for start, accepted in zip(starts, results):
                    if accepted is not None:
                        evaluated[start] = accepted
                        decoded_any = True
            else:
                for start in starts:
                    accepted = score_one(start)
                    if accepted is not None:
                        evaluated[start] = accepted
                        decoded_any = True
            if sum(1 for accepted in evaluated.values()
                   if accepted >= burst_frames) >= target:
                break
        if not decoded_any:
            return None
        chosen = _choose_lr_scan_bursts(evaluated, burst_frames, target)
        if not chosen:
            return replace(plan, bursts=(), positions_s=())
        bursts = tuple(tuple(range(start, start + burst_frames)) for start in chosen)
        positions = tuple(float(start) / fps for start in chosen)
        return replace(plan, bursts=bursts, positions_s=positions)

    def _extract_calibration_probe_bursts(self, plan):
        """Seam for LR+HR burst extraction; returns ``None`` when unsupported or on error.

        The default decodes independent probe frames and applies every
        ``extraRestorationModels`` entry in list order before ``upscaleOption(frame)``,
        capturing the post-restoration ``frame.get_frame_tensor()`` as ``lr_tensor`` (the
        exact domain the render gate consumes) and the upscale output as ``hr_frame``.
        Override this method or set ``_calib_probe_extractor = callable(plan)`` to a
        backend-specific extractor that obeys the :meth:`_validate_calibration_probe_bursts`
        contract: it must use an independent decode of the source (never consume
        ``readBuffer``'s or ``_up_in``'s queue) with the same ``width``/``height``/
        ``borderX``/``borderY``, ``hdr_mode``, ``high_bitdepth``, colour matrix/range,
        ``start_time``/``end_time``, ``modelScale``, ``extraRestorationModels`` in list
        order and ``upscaleOption``/postprocess as the render path. A custom extractor is
        responsible for emitting the post-restoration LR tensor. A failure here is never
        fatal: the render continues on the W3 streaming path.
        """
        extractor = getattr(self, "_calib_probe_extractor", None)
        if extractor is None:
            def extractor(p):
                fps = float(getattr(self, "fps", 0.0) or 0.0)
                if fps <= 0.0:
                    raise ValueError("fps unavailable")
                restoration = getattr(self, "extraRestorationModels", None) or ()
                pairs = [(indices, len(indices)) for indices in p.bursts if indices]
                if (self._can_parallel_probe_decode() and len(pairs) > 1):
                    from concurrent.futures import ThreadPoolExecutor

                    with ThreadPoolExecutor(max_workers=min(self._prescan_worker_count(), len(pairs))) as pool:
                        decoded = list(pool.map(
                            lambda item: self._decode_probe_frames(float(item[0][0]) / fps, item[1]),
                            pairs))
                else:
                    decoded = [self._decode_probe_frames(float(indices[0]) / fps, count)
                               for indices, count in pairs]
                out = []
                for (indices, _count), frames in zip(pairs, decoded):
                    lr_list, hr_list = [], []
                    for frame in frames:
                        restored = (self._apply_calibration_probe_restoration(frame)
                                    if restoration else frame)
                        lr_tensor = restored.get_frame_tensor()
                        hr_frame = self.upscaleOption(restored)
                        if hr_frame is None:
                            raise RuntimeError("probe model call returned no output")
                        lr_list.append(lr_tensor)
                        hr_list.append(hr_frame)
                    out.append({"indices": tuple(indices), "lr": lr_list, "hr": hr_list})
                return out
        try:
            bursts = extractor(plan)
        except Exception as exc:
            restoration_hint = (" (restoration -> upscale chain)" if getattr(
                self, "extraRestorationModels", None) else "")
            log(f"auto gate: calibration probe extraction failed ({exc}){restoration_hint}; "
                "falling back to streaming calibration")
            return None
        return self._validate_calibration_probe_bursts(bursts, plan)

    def _collect_prescan_lr_row(self):
        """Collect one wide LR D1 share row over both candidate gates (no model calls)."""
        gates = getattr(self, "_calib_gates", {})
        mean_gate = gates.get("mean_abs")
        coarse_gate = gates.get("coarse")
        if mean_gate is None or coarse_gate is None:
            return
        mean_lr = float(getattr(mean_gate, "last_delta", 0.0) or 0.0)
        coarse_lr = float(getattr(coarse_gate, "last_delta", 0.0) or 0.0)
        if not (math.isfinite(mean_lr) and math.isfinite(coarse_lr)):
            return
        if mean_lr <= 0.0 or coarse_lr <= 0.0:
            return
        rows = getattr(self, "_calib_lr_share_rows", None)
        if rows is None:
            rows = self._calib_lr_share_rows = []
        rows.append((mean_lr, not bool(getattr(mean_gate, "last_guard_rejected", False)),
                     coarse_lr, not bool(getattr(coarse_gate, "last_guard_rejected", False))))

    def _reset_pre_scan_tuners(self):
        """Rebuild clean tuners for the current mode after a partial pre-scan falls back."""
        common = getattr(self, "_calib_tuner_common_kwargs", None)
        tuners = getattr(self, "_calib_tuners", None)
        if common is None or not tuners or "mean_abs" not in tuners:
            return
        tuner_type = tuners["mean_abs"].__class__
        downgraded = getattr(self, "_auto_mode", None) == "mean_abs_fallback"
        common = {k: v for k, v in common.items() if k != "auto_settle"}
        self._calib_tuners = {
            "mean_abs": tuner_type(noise_floor_refuse=1.5, min_informative=None,
                                   auto_settle=downgraded, **common),
            "coarse": tuner_type(noise_floor_refuse=None, min_informative=2.0,
                                 auto_settle=False, **common),
        }
        self.autoTuner = self._calib_tuners["mean_abs"]
        self._calib_shared = []

    def _collect_extra_wide_lr_rows(self, plan, target_rows=32):
        """No-model LR-only sweep over extra content positions for a wider D1 population."""
        fps = float(getattr(self, "fps", 0.0) or 0.0)
        total = int(getattr(self, "totalOutputFrames", 0) or 0)
        if fps <= 0.0 or total <= 0:
            return
        rows = getattr(self, "_calib_lr_share_rows", None)
        if rows is None:
            rows = self._calib_lr_share_rows = []
        needed = int(target_rows) - len(rows)
        if needed <= 0:
            return
        gates = getattr(self, "_calib_gates", {})
        if "mean_abs" not in gates or "coarse" not in gates:
            return
        from .utils.TemporalReuse import ReferenceFrameGate

        def clone_gate(proto):
            return ReferenceFrameGate(
                threshold=float(getattr(proto, "threshold", 5.0)),
                max_chain=int(getattr(proto, "max_chain", 4) or 4),
                pixel_veto=getattr(proto, "pixel_veto", None),
                statistic=str(getattr(proto, "statistic", "mean_abs")),
                max_block_mean=getattr(proto, "max_block_mean", None),
                max_reuse_shift=getattr(proto, "max_reuse_shift", None),
                max_residual_share=getattr(proto, "max_residual_share", None),
            )

        mean_gate = clone_gate(gates["mean_abs"])
        coarse_gate = clone_gate(gates["coarse"])
        duration = total / fps
        bursts_needed = max(1, min(8, (needed + 1) // 2))
        positions = [duration * (0.08 + 0.84 * (index + 0.5) / bursts_needed)
                     for index in range(bursts_needed)]

        def decode_one(position):
            try:
                return self._decode_probe_frames(position, 3), None
            except Exception as exc:
                return None, exc

        if self._can_parallel_probe_decode() and len(positions) > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=min(self._prescan_worker_count(), len(positions))) as pool:
                decoded = list(pool.map(decode_one, positions))
        else:
            decoded = [decode_one(position) for position in positions]

        for position, (frames, error) in zip(positions, decoded):
            if len(rows) >= target_rows:
                break
            if error is not None:
                log(f"auto gate: LR-only probe sweep failed at {position:.2f}s ({error})")
                break
            mean_gate.reset()
            coarse_gate.reset()
            for frame in frames:
                lr_tensor = frame.get_frame_tensor()
                mean_gate.is_duplicate(lr_tensor, force_miss=True)
                coarse_gate.is_duplicate(lr_tensor, force_miss=True)
                mean_d = float(getattr(mean_gate, "last_delta", 0.0) or 0.0)
                coarse_d = float(getattr(coarse_gate, "last_delta", 0.0) or 0.0)
                if (math.isfinite(mean_d) and math.isfinite(coarse_d)
                        and mean_d > 0.0 and coarse_d > 0.0):
                    rows.append((mean_d,
                                 not bool(getattr(mean_gate, "last_guard_rejected", False)),
                                 coarse_d,
                                 not bool(getattr(coarse_gate, "last_guard_rejected", False))))

    @staticmethod
    def _record_pre_scan_counts(info, extracted):
        """Keep probe/model-frame counts in sync before either logging or the finally block."""
        info["probe_frames"] = max(int(info.get("probe_frames", 0)), extracted)
        measure_frames = int(info.get("model_measure_frames",
                                     1 if info.get("model_measure_call") else 0))
        info["model_frames_used"] = info["probe_frames"] + measure_frames

    def _certify_pre_scan_probes(self, bursts, plan, info):
        """Shared HR burst certification of both candidates, then one settle/switch."""
        config = getattr(self, "_calib_sampling_config", None)
        if config is None:
            return False, "sampling_config_unavailable"
        extracted = sum(len(burst.get("hr", ())) for burst in bursts)
        measure_frames = int(info.get("model_measure_frames",
                                     1 if info.get("model_measure_call") else 0))
        coverage = getattr(self, "_calib_coverage", None)
        if coverage is None:
            info["probe_frames"] = extracted
            info["model_frames_used"] = extracted + measure_frames
            return False, "coverage_unavailable"
        self._calib_prev_luma = None
        self._calib_lr_share_rows = []
        self._calib_rgb_acceptance_available = False
        self._calib_packed_rgb_fallbacks = 0
        saved_settle_at = getattr(self, "_calib_settle_at", 16)
        mean_tuner = getattr(self, "_calib_tuners", {}).get("mean_abs")
        saved_auto_settle = getattr(mean_tuner, "auto_settle", None)
        # Defer settling until all shared bursts (and their chain-4 depths) have been scored.
        self._calib_settle_at = 10 ** 9
        if mean_tuner is not None:
            mean_tuner.auto_settle = False
        info["bursts"] = len(bursts)
        info["burst_frames"] = plan.burst_frames
        info["positions_s"] = list(plan.positions_s)
        info["probe_frames"] = 0
        try:
            for burst in bursts:
                self._calib_reset_histories()
                self._calib_prev_luma = None
                for gate in getattr(self, "_calib_gates", {}).values():
                    if hasattr(gate, "reset"):
                        gate.reset()
                for lr_tensor, hr_frame in zip(burst["lr"], burst["hr"]):
                    coverage = getattr(self, "_calib_coverage", None)
                    if coverage is None:
                        return False, "coverage_unavailable"
                    if not getattr(self, "_auto_statistic_dual", False):
                        return False, "rgb_acceptance_unavailable"
                    for gate in self._calib_gates.values():
                        gate.is_duplicate(lr_tensor, force_miss=True)
                    self._calibrate_gate(hr_frame, lr_tensor)
                    info["probe_frames"] += 1
                    quality = coverage.summary().get("last_quality")
                    if quality is not None and quality.eligible:
                        self._collect_prescan_lr_row()
                    if not self._calib_rgb_acceptance_available and getattr(self, "_hr_rgb8", None):
                        self._calib_rgb_acceptance_available = True
            if not getattr(self, "extraRestorationModels", None):
                # With restoration active the raw source LR is out of the gate's post-restoration
                # domain; applying restoration in a wide sweep would spend unbudgeted model calls.
                # Shared restored probe rows remain the LR population (20 >= min 16 rows).
                try:
                    self._collect_extra_wide_lr_rows(plan)
                except Exception as exc:
                    log(f"auto gate: extra LR-only D1 sweep failed ({exc}); using shared probe rows")
            if not getattr(self, "_auto_statistic_dual", False):
                return False, "rgb_acceptance_unavailable"
            coverage = getattr(self, "_calib_coverage", None)
            if coverage is None:
                return False, "coverage_unavailable"
            if not coverage.ready() or len(self._calib_shared) < max(4, min(16, len(bursts) * 2)):
                return False, "too_few_eligible_probe_frames"
            if len(self._calib_lr_share_rows) < _CALIB_PRESCAN_LR_MIN_ROWS:
                return False, "too_few_wide_lr_rows"
            self._calib_settle_at = saved_settle_at
            # A probe is not a render frame: drop probe references so the live gate starts
            # the main loop fresh (and cannot emit a cached probe picture).
            for gate in self._calib_gates.values():
                if hasattr(gate, "reset"):
                    gate.reset()
            info["enabled"] = True
            info["reason"] = "ok"
            info["fallback_used"] = False
            # _finish_auto_dual_switch emits the one pre-scan summary line; counts must be
            # final before that log, not only in the finally block below.
            self._record_pre_scan_counts(info, extracted)
            self._finish_auto_dual_switch(pre_scan=True)
            # The streaming driver applies the chosen threshold/chain right after its settle;
            # the pre-scan path used to skip this call, leaving the selected gate at its
            # constructor seed (observed: coarse certified 4/chain-1 but ran 5/chain-4).
            self._apply_auto_gate_choice()
            self._release_auto_calibration()
            return True, "ok"
        except Exception as exc:
            return False, f"probe_certification_failed: {exc}"
        finally:
            self._calib_settle_at = saved_settle_at
            if mean_tuner is not None and saved_auto_settle is not None:
                mean_tuner.auto_settle = saved_auto_settle
            # Probe/model-frame counts must name the model calls extraction actually made,
            # even when certification fails or raises before its own counters finish.
            self._record_pre_scan_counts(info, extracted)

    def _pre_scan_fallback(self, reason: str):
        """Record the streaming fallback and log one pre-scan summary line."""
        info = self._pre_scan_info()
        info["enabled"] = False
        info["reason"] = reason
        info["fallback_used"] = True
        plan = getattr(self, "_calib_pre_scan_plan", None)
        if plan is not None:
            info["burst_frames"] = plan.burst_frames
            info["budget_s"] = plan.budget_s
            info["model_seconds_per_frame"] = plan.model_seconds_per_frame
        downgraded = getattr(self, "_auto_mode", None) == "mean_abs_fallback"
        if (getattr(self, "_calib_pre_scan_tried", False)
                and (info.get("probe_frames", 0) > 0 or downgraded)):
            self._reset_pre_scan_tuners()
            if downgraded:
                self._auto_statistic_dual = False
                self._auto_dual_settled = True
                self._reuse_statistic_effective = "mean_abs"
                self.temporalReuse = self._calib_gates.get("mean_abs", self.temporalReuse)
                self._calib_settle_at = self._calib_tuners["mean_abs"].calibration_window
                info["winner"] = "mean_abs"
            for gate in getattr(self, "_calib_gates", {}).values():
                if hasattr(gate, "reset"):
                    gate.reset()
            self._calib_reset_histories()
            config = getattr(self, "_calib_sampling_config", None)
            if config is None:
                from .utils.CalibrationSampling import CalibrationSamplingConfig
                config = self._calib_sampling_config = _calibration_stream_config(
                    CalibrationSamplingConfig())
            from .utils.CalibrationSampling import CalibrationCoverage
            self._calib_coverage = CalibrationCoverage(config)
            self._calib_prev_luma = None
            self._calib_lr_share_rows = []
            self._calib_sampling_summary = None
            self._calib_rgb_acceptance_available = False
            self._calib_packed_rgb_fallbacks = 0
        self._log_pre_scan_summary()

    def _run_calibration_pre_scan(self):
        """One bounded pre-scan attempt before the main render loop; never crashes a render."""
        if getattr(self, "_calib_pre_scan_tried", False):
            return
        if not getattr(self, "_auto_statistic_dual", False):
            return
        self._calib_pre_scan_tried = True
        info = self._pre_scan_info()
        try:
            plan, reason = self._plan_calibration_pre_scan()
            if plan is None or not plan.enabled:
                self._pre_scan_fallback(reason)
                return
            if self._has_builtin_probe_decoder():
                # First-run per-system worker benchmark (cached on later launches). Never runs for an
                # injected/custom decoder, which stays sequential, and never fails the pre-scan.
                resolver = getattr(self, "_calib_prescan_worker_resolver", None)
                self._calib_prescan_workers = (
                    resolver() if callable(resolver) else _resolve_prescan_worker_count(
                        state_path=getattr(self, "gpu_profile_path", None)))
            if getattr(self, "_calib_probe_extractor", None) is None:
                guided = self._lr_guided_probe_plan(plan)
                if guided is not None:
                    if not guided.bursts:
                        self._pre_scan_fallback("no_eligible_probe_frames")
                        return
                    plan = guided
                    self._calib_pre_scan_plan = plan
            bursts = self._extract_calibration_probe_bursts(plan)
            if bursts is None:
                self._pre_scan_fallback("probe_extractor_unavailable")
                return
            certified, reason = self._certify_pre_scan_probes(bursts, plan, info)
            if not certified:
                self._pre_scan_fallback(reason)
        except Exception as exc:
            self._pre_scan_fallback(f"pre_scan_failed: {exc}")

    def _apply_prescan_lr_share(self, winner):
        """Wide LR D1 selection from paired shares; uncertainty/insufficient rows -> mean_abs."""
        from .utils.CalibrationSampling import paired_share_summary

        info = self._pre_scan_info()
        rows = list(getattr(self, "_calib_lr_share_rows", []))
        mean_tuner = self._calib_tuners["mean_abs"]
        coarse_tuner = self._calib_tuners["coarse"]
        summary = paired_share_summary(rows, mean_tuner.chosen, coarse_tuner.chosen,
                                       margin=_CALIB_PRESCAN_D1_MARGIN)
        both_certified = (mean_tuner.chosen is not None and coarse_tuner.chosen is not None
                          and bool(getattr(self, "_calib_rgb_acceptance_available", False)))
        confident = (both_certified and summary["n"] >= _CALIB_PRESCAN_LR_MIN_ROWS
                     and summary["ci_low"] > 0.0)
        if confident:
            winner = "coarse" if summary["recommend_coarse"] else "mean_abs"
        elif both_certified:
            winner = "mean_abs"
        summary["confident"] = bool(confident)
        summary["winner"] = winner
        info["lr_share"] = summary
        info["winner"] = winner
        log(f"auto gate: wide LR D1 share n={summary['n']} "
            f"share_mean_abs={summary['share_mean_abs']:.4f} "
            f"share_coarse={summary['share_coarse']:.4f} delta={summary['delta']:+.4f} "
            f"CI=[{summary['ci_low']:+.4f}, {summary['ci_high']:+.4f}] "
            f"recommend_coarse={summary['recommend_coarse']} confident={confident} "
            f"-> {winner}")
        return winner

    def _log_pre_scan_summary(self):
        """One settle/fallback line naming both candidates, probes, LR n/delta/CI and winner."""
        info = getattr(self, "_calib_pre_scan", None)
        if info is None or info.get("logged"):
            return
        info["logged"] = True
        candidates = info.get("candidates") or getattr(self, "_auto_candidates", {})
        cand_text = ", ".join(
            f"{stat}: chosen {candidates[stat]['chosen_threshold']} "
            f"chain {candidates[stat]['chosen_chain']} "
            f"share {candidates[stat]['shared_reuse_share']:.3f}"
            for stat in ("mean_abs", "coarse")
            if stat in candidates and "shared_reuse_share" in candidates[stat]
        ) or "none"
        lr = info.get("lr_share") or {}
        lr_text = (f"n={lr.get('n', 0)}, delta={lr.get('delta', 0.0):+.4f}, "
                   f"CI=[{lr.get('ci_low', 0.0):+.4f}, {lr.get('ci_high', 0.0):+.4f}], "
                   f"recommend_coarse={lr.get('recommend_coarse', False)}")
        log(f"auto gate: pre-scan summary (enabled {info['enabled']}, reason {info['reason']}, "
            f"probes {info['probe_frames']}, model frames {info['model_frames_used']}, "
            f"budget {info['budget_s']}s at {info['model_seconds_per_frame']}s/frame, "
            f"LR share {lr_text}, candidates {cand_text}, winner {info['winner']}, "
            f"fallback_used {info['fallback_used']})")

    def _calib_packed_rgb8_torch(self, tensor, height, width, *, high_bitdepth: bool, matrix: str):
        """Decode a packed YUV tensor to stride-2 uint8 RGB on the tensor's own device.

        The previous path copied the whole 1-D payload to CPU and decoded it with float64 numpy per probe frame; on
        the calibration pre-scan that cost ~0.3-0.4 s per frame (~7.4 s for 20 frames, measured 2026-12-26). The
        arithmetic and rounding match ``utils.CalibrationYuv.packed_yuv_to_rgb8`` byte for byte; the caller keeps
        the numpy helper as the CPU/no-torch fallback.
        """
        if height <= 0 or width <= 0:
            raise ValueError(f"invalid packed YUV dimensions {height}x{width}")
        from .utils.YuvMatrices import luma_coefficients, normalize_matrix
        key = normalize_matrix(matrix)
        if key is None:
            raise ValueError(f"unsupported packed YUV matrix/depth: {matrix!r}/{high_bitdepth}")
        kr, kg, kb = luma_coefficients(key)
        ch = (height + 1) // 2
        cw = (width + 1) // 2
        expected = height * width + 2 * ch * cw
        flat = tensor.detach().reshape(-1)
        if int(flat.numel()) != expected:
            raise ValueError(
                f"samples length {int(flat.numel())} does not match {height}x{width} planar YUV "
                f"(expected {expected})")
        expected_dtype = torch.uint16 if high_bitdepth else torch.uint8
        if tensor.dtype != expected_dtype:
            raise ValueError(f"packed YUV dtype {tensor.dtype} does not match high_bitdepth={high_bitdepth}")
        y_size = height * width
        c_size = ch * cw
        y_plane = flat[:y_size].view(height, width)[::2, ::2].to(torch.float64)
        u_plane = flat[y_size:y_size + c_size].view(ch, cw).to(torch.float64)
        v_plane = flat[y_size + c_size:].view(ch, cw).to(torch.float64)
        if high_bitdepth:
            y = (y_plane - 64.0) / 876.0
            cb = (u_plane - 512.0) / 896.0
            cr = (v_plane - 512.0) / 896.0
        else:
            y = (y_plane - 16.0) / 219.0
            cb = (u_plane - 128.0) / 224.0
            cr = (v_plane - 128.0) / 224.0
        r = y + 2.0 * (1.0 - kr) * cr
        b = y + 2.0 * (1.0 - kb) * cb
        g = (y - kr * r - kb * b) / kg
        rgb = torch.stack((r, g, b), dim=0).unsqueeze(0).clamp(0.0, 1.0)
        return (rgb * 255.0).round().to(torch.uint8)

    def _calib_packed_rgb8(self, tensor, hr_frame):
        """Decode a 1-D packed YUV calibration payload to the stride-2 uint8 RGB grid.

        The int8 tail can hand over the pipe payload itself (yuv420p uint8 or yuv420p10le
        uint16) instead of an RGB tensor. The GPU path keeps the payload on its device and
        decodes with the same arithmetic as ``utils.CalibrationYuv.packed_yuv_to_rgb8``; the
        pure-numpy helper stays as the fallback for a numpy/fake tensor. Any unsupported/corrupt
        payload returns None (never crash a render) and is counted once for the report.
        """
        try:
            from .utils.CalibrationYuv import packed_yuv_to_rgb8
            from .utils.YuvMatrices import normalize_matrix

            high_bitdepth = tensor.dtype == getattr(torch, "uint16", None)
            if high_bitdepth:
                matrix = str(getattr(hr_frame, "yuv10_matrix", None)
                             or ("bt2020" if getattr(self, "hdr_mode", False) else "bt709")).lower()
            else:
                matrix = str(getattr(hr_frame, "yuv8_matrix", None) or "bt709").lower()
            matrix = normalize_matrix(matrix) or "bt709"
            height, width = int(hr_frame.height), int(hr_frame.width)
            tensor_type = getattr(torch, "Tensor", None)
            if tensor_type is not None and isinstance(tensor, tensor_type):
                return self._calib_packed_rgb8_torch(
                    tensor, height, width, high_bitdepth=high_bitdepth, matrix=matrix)
            samples = tensor.detach().reshape(-1).cpu().numpy()
            rgb = packed_yuv_to_rgb8(
                samples, height, width,
                high_bitdepth=high_bitdepth, matrix=matrix, stride=2)
            out = torch.from_numpy(rgb)
            device = getattr(tensor, "device", None)
            if device is not None:
                out = out.to(device)
            return out
        except Exception as exc:
            self._calib_packed_rgb_fallbacks = getattr(self, "_calib_packed_rgb_fallbacks", 0) + 1
            if self._calib_packed_rgb_fallbacks == 1:
                log(f"auto gate: packed YUV calibration payload could not be decoded ({exc}); "
                    "using the luma proxy instead")
            return None

    def _calibrate_gate(self, hr_frame, lr_tensor=None):
        """Feed the auto tuner once per rendered frame: the gate's LR delta is free (it was
        just computed) and the HR delta costs one 1/8 luma pool of the output."""
        import torch.nn.functional as F        # no clone: the frame already owns the tensor and this runs before it is handed on
        tensor = getattr(hr_frame, "_tensor", None)
        block = 32 * max(1, int(self.modelScale or 1))
        # stride-2 subsample first: the statistic is a block mean, so halving the grid changes
        # it by well under a level while cutting the read by 4x
        dual = bool(getattr(self, "_auto_statistic_dual", False))
        is_packed = False
        try:
            if tensor is not None and hr_frame._is_raw_payload():
                is_packed = True
                # the tail wrote the pipe payload itself: the Y plane IS the luma, no decode needed.
                # yuv420p is uint8 codes /255; yuv420p10le is uint16 codes /1023, which lands on the same
                # ~0.063..0.92 limited-range scale as the 8-bit path (both keep the tuner's units comparable).
                h, w = int(hr_frame.height), int(hr_frame.width)
                div = 255.0 if tensor.dtype == torch.uint8 else 1023.0
                luma = tensor[: h * w].view(1, 1, h, w).float() / div
                luma = luma[:, :, ::2, ::2]
            else:
                if tensor is None:
                    tensor = hr_frame.get_frame_tensor()
                luma = tensor[:, :, ::2, ::2].mean(dim=1, keepdim=True).float()
        except Exception as exc:
            # Unsupported/unavailable tensor: fail open (eligible), never crash the render.
            self._calib_luma_fallbacks = getattr(self, "_calib_luma_fallbacks", 0) + 1
            if self._calib_luma_fallbacks == 1:
                log(f"auto gate: calibration luma unavailable ({exc}); treating frames as eligible")
            luma = None
        # W3: filter the streaming calibration population on the same HR luma path before any
        # tuner sample or cross-frame history is derived. Bare stubs/non-auto paths fail open.
        sampled = self._calib_sample_frame(luma)
        if sampled is False:
            self._calib_reset_histories()
            self._calib_resolve_patience_if_exhausted()
            return
        if luma is None:
            # No usable luma to price deltas on: keep calibration moving without inventing samples.
            switched = self._calibrate_dual((), (), ()) if dual else False
            self._apply_auto_gate_choice()
            if switched:
                self._release_auto_calibration()
            else:
                self._calib_resolve_patience_if_exhausted()
            return
        k = max(1, block // 16)
        grid = F.avg_pool2d(F.avg_pool2d(luma, 8), k, ceil_mode=True) * 255.0
        # The tuner has to score a candidate the way the gate will actually use it: a frame
        # may be served from a reference up to `max_chain` frames old, and that is where the
        # visible error comes from. Measured on the film clip at threshold 5.0 with chain 4,
        # the worst frames were 34.7 dB while a single-step model predicted "p90 error under
        # 2 levels". So keep the recent grids and take the worst delta over every chain depth
        # the gate can reach.
        history = getattr(self, "_hr_history", None)
        if history is None:
            history = self._hr_history = []
        # The gate drops its reference at a scene cut, so a frame in the next shot is never served
        # from the previous one. The tuner's history has to reset at the same frames, or its
        # "two frames back" delta measures reusing across the cut - a configuration the gate does
        # not have. Measured on grainy clip ep01: with the history spanning cuts, calm frames read
        # 0.2 at depth 1 and 16-35 at depths 2-4, so the chain was pinned to 1 on every title whose
        # first 16 frames contain a cut, and forcing chain 4 by hand measured 0.005% (the same as
        # chain 1) at 1.7x. With the reset, the depths describe what the chain can actually do.
        if getattr(self.temporalReuse, "last_scene_cut", False):
            history.clear()
        if any(getattr(past, "shape", None) != tuple(grid.shape) for past in history):
            # Geometry/pooling changed between calibration frames: never compare mismatched grids.
            history.clear()
            self._calib_reset_histories()
            history = self._hr_history
        depth = int(getattr(self.temporalReuse, "max_chain", 0) or 0)
        coarse_gate = self._calib_gates.get("coarse") if dual else None
        # The acceptance statistic, on the same calibration frames and for free: the tuner has been
        # certifying a block-mean proxy (2 levels at depth 1, 12 deeper) while the pictures are
        # judged by "share of pixels more than 8 levels off in any RGB channel, worst frame of the
        # sample". Two instruments, so a rule that "proved" the error could still fail the bar -
        # which is exactly the class of mistake this whole investigation is about. Stride-2 RGB at
        # 8 bits is 6 MB per 4K frame and four of them fit in the gate's own budget.
        accept_mean = []
        accept_coarse = []
        if not hasattr(self, "_accept_pixel"):
            self._accept_pixel = []
            self._accept_emitted = []
        frames = getattr(self, "_hr_rgb8", None)
        if frames is None:
            frames = self._hr_rgb8 = []
        # The acceptance estimate needs an RGB tensor. The int8 tail can hand over a PACKED yuv420p payload
        # instead (11.87 MB for a 4K frame, no fp16 RGB intermediate), and slicing that as a 4-D tensor killed
        # the render thread on 2026-11-20 - the first run where int8, reuse-by-default and the auto tuner met.
        # Decode that payload into the same stride-2 RGB8 grid; when neither path yields RGB, downgrade
        # non-destructively to the proxy instead of certifying coarse on proxy-only evidence.
        rgb_capable = tensor is not None and tensor.dim() == 4 and tensor.shape[1] >= 3
        rgb8 = None
        if not rgb_capable and is_packed:
            rgb8 = self._calib_packed_rgb8(tensor, hr_frame)
            rgb_capable = rgb8 is not None
        if rgb_capable:
            self._calib_rgb_acceptance_available = True
            if rgb8 is None:
                rgb8 = (tensor[:, :, ::2, ::2].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
            if any(getattr(past, "shape", None) != tuple(rgb8.shape) for past in frames):
                # Geometry changed between frames: drop incompatible RGB/shift history.
                frames.clear()
                for name in ("_hr_shift_steps", "_accept_pixel", "_accept_emitted"):
                    stored = getattr(self, name, None)
                    if stored is not None:
                        stored.clear()
            # In dual mode both acceptance instruments are computed from the SAME shared artefacts;
            # otherwise only the configured statistic's instrument runs, as before.
            want_coarse = dual or self._effective_reuse_statistic() == "coarse"
            # At the coarse statistic the acceptance statistic is taken at the SAME scale as the decision.
            # Otherwise the certifier counts the scan's registration and the dust dots as damage - the very
            # difference the decision was built to ignore - and no threshold can ever pass: measured on the
            # denoised denoised film, a reuse the gate accepted at the coarse scale reads 1.5% of pixels at the
            # pixel scale of which 1.1% is dust dots, against a 0.1% bar.
            coarse_src = coarse_gate if coarse_gate is not None else self.temporalReuse
            sigma = (getattr(coarse_src, "coarse_sigma", 3.0) * float(self.modelScale or 1)) / 2.0 if want_coarse else 0.0
            # What a reuse at distance d actually EMITS, not what the stale frame costs: the cached output
            # moved by the translation the gate measured for that distance, plus the LR residual that the
            # corrector adds (upscaled the way it does it). Both halves matter and they are separable:
            # measured on the denoised denoised film against the fresh model output at the coarse scale, the
            # stale frame reads 0.343%, the moved one 0.181%, and moved+residual 0.000% (5 consecutive pairs
            # of a real render pair). Without this the certifier prices the verbatim fallback and refuses
            # material the emission handles - 0.28-0.40% against a 0.1% bar at depth 1.
            shifts = getattr(self, "_hr_shift_steps", None)
            if shifts is None:
                shifts = self._hr_shift_steps = []
            shift_src = coarse_gate if coarse_gate is not None else self.temporalReuse
            shift = tuple(getattr(shift_src, "last_shift_step", (0.0, 0.0)) or (0.0, 0.0))
            shifts.append((float(shift[0]), float(shift[1])))
            if len(shifts) > max(1, depth) + 1:
                del shifts[:-(max(1, depth) + 1)]
            lr_window = self._lr_history(lr_tensor, depth)
            # LR pixels -> the stride-2 acceptance grid of the HR output
            to_grid = float(self.modelScale or 1) / 2.0
            for distance, past in enumerate(reversed(frames[-max(depth, 1):]), start=1):
                pixel_delta = (rgb8.to(torch.int16) - past.to(torch.int16)).abs().max(dim=1).values
                pixel_share = float((pixel_delta > 8).float().mean()) * 100.0
                self._accept_pixel.append(pixel_share)
                del self._accept_pixel[:-512]
                accept_mean.append(pixel_share)
                moved = None
                if want_coarse:
                    accumulated = (sum(s[0] for s in shifts[-distance:]),
                                   sum(s[1] for s in shifts[-distance:]))
                    moved = self._accept_shift(past, accumulated[0] * to_grid, accumulated[1] * to_grid)
                    base_lr = lr_window[distance] if len(lr_window) > distance else None
                    if base_lr is not None:
                        aligned = self._accept_shift(base_lr, accumulated[0], accumulated[1])
                        residual = (lr_tensor - aligned).float()
                        if abs(to_grid - 1.0) > 1e-6:
                            residual = torch.nn.functional.interpolate(
                                residual, scale_factor=to_grid, mode="nearest")
                        moved = moved + residual * 255.0
                    delta = (self._accept_lowpass(rgb8, sigma).to(torch.int16)
                             - self._accept_lowpass(moved.clamp(0, 255), sigma).to(torch.int16)).abs().max(dim=1).values
                    share_coarse = float((delta > 8).float().mean()) * 100.0
                    # the number the OLD bar would judge, on the emission rather than on the stale frame:
                    # dust dots plus whatever registration the warp left. Reported, never certified.
                    emitted = float(((moved - rgb8).abs().max(dim=1).values > 8).float().mean()) * 100.0
                    self._accept_emitted.append(emitted)
                    del self._accept_emitted[:-512]
                else:
                    share_coarse = pixel_share
                accept_coarse.append(share_coarse)
        elif (dual or (getattr(self, "_calib_coverage", None) is not None
                       and getattr(self, "_calib_sampling_config", None) is not None)):
            # Never select coarse on proxy-only evidence (unknown/corrupt packed payload / no _tensor).
            # Non-destructive downgrade: keep the eligibility filter and mean tuner until settle.
            self._disable_auto_selection("RGB acceptance samples are unavailable")
            rgb_capable = False
            dual = False
        elif not getattr(self, "_calib_rgb_skipped", False):
            log("auto gate: the output frame is a packed yuv420p payload, so the acceptance estimate (share of "
                "pixels >8 levels in RGB) is not computed on it; the luma grids still certify the threshold")
            self._calib_rgb_skipped = True
        dual_switched = False
        if history:
            # one delta per chain depth, so the tuner can certify "two frames deep" when
            # "four" is too stale rather than throwing the gate away
            deltas = [float(abs(grid - past).max().item())
                      for past in reversed(history[-max(depth, 1):])]
            if dual:
                coverage = getattr(self, "_calib_coverage", None)
                dual_switched = self._calibrate_dual(
                    deltas, accept_mean, accept_coarse,
                    patience_exhausted=bool(coverage is not None and coverage.fallback_allowed()))
            elif self.autoTuner is not None:
                lr_delta = float(getattr(self.temporalReuse, "last_delta", 0.0) or 0.0)
                accept = (accept_coarse if self._effective_reuse_statistic() == "coarse"
                          else accept_mean)
                self.autoTuner.add(lr_delta, deltas, accept)
        if os.environ.get("RVE_CALIB_DEBUG") == "1":
            log(f"calib: depth {depth}, hr frames {len(frames)}, accept {len(accept_mean)}, "
                f"lr {float(getattr(self.temporalReuse, 'last_delta', 0.0) or 0.0):.2f}")
        if rgb8 is not None:
            frames.append(rgb8)
            if len(frames) > max(1, depth):
                del frames[:-max(1, depth)]
        history.append(grid)
        if len(history) > max(1, depth):
            del history[:-max(1, depth)]
        self._hr_grid_prev = grid
        self._apply_auto_gate_choice()
        mean_settled = (not dual and getattr(self, "_calib_coverage", None) is not None
                        and (self.autoTuner is None or self.autoTuner.ready))
        if dual_switched or mean_settled:
            self._release_auto_calibration()
        else:
            self._calib_resolve_patience_if_exhausted()

    def _calibrate_dual(self, deltas, accept_mean, accept_coarse, *,
                        patience_exhausted: bool = False) -> bool:
        """Feed both candidates from one shared calibration frame; settle/switch once at the window."""
        samples = {}
        for stat, accept in (("mean_abs", accept_mean), ("coarse", accept_coarse)):
            gate = self._calib_gates[stat]
            tuner = self._calib_tuners[stat]
            lr_delta = float(getattr(gate, "last_delta", 0.0) or 0.0)
            reuse_allowed = not bool(getattr(gate, "last_guard_rejected", False))
            tuner.add(lr_delta, deltas, accept, reuse_allowed=reuse_allowed)
            samples[stat] = (lr_delta, reuse_allowed)
        if all(samples[s][0] > 0 for s in samples) and deltas:
            self._calib_shared.append(samples)
        if len(self._calib_shared) < self._calib_settle_at and not patience_exhausted:
            return False
        self._finish_auto_dual_switch(patience_exhausted=patience_exhausted)
        return True

    def _finish_auto_dual_switch(self, *, patience_exhausted: bool = False,
                                 pre_scan: bool = False) -> None:
        """Settle both tuners once and switch the live gate to the selected candidate."""
        for tuner in self._calib_tuners.values():
            tuner.settle()
        winner, shares = self._select_auto_statistic()
        if pre_scan:
            winner = self._apply_prescan_lr_share(winner)
        if getattr(self, "_calib_pre_scan", None) is not None:
            info = self._calib_pre_scan
            info["winner"] = winner
            info["candidates"] = {
                stat: {key: self._auto_candidates[stat][key]
                       for key in ("chosen_threshold", "chosen_chain",
                                   "shared_reuse_share", "eligible_frames")}
                for stat in ("mean_abs", "coarse") if stat in self._auto_candidates
            }
        self._auto_selected_statistic = winner
        self._reuse_statistic_effective = winner
        self.temporalReuse = self._calib_gates[winner]
        chosen_tuner = self._calib_tuners[winner]
        chosen_tuner.selected_statistic = winner
        self.autoTuner = chosen_tuner
        self._auto_statistic_dual = False
        self._auto_dual_settled = True
        self._auto_mode = "dual"
        self._log_calibration_sampling_summary(
            fallback=patience_exhausted,
            reason=("bounded patience reached with too few eligible samples"
                    if patience_exhausted else None))
        log("auto gate: selected " + winner + " from the shared calibration population ("
            + ", ".join(f"{stat}: chosen {self._auto_candidates[stat]['chosen_threshold']}, "
                        f"guard-aware reuse {shares[stat] * 100:.1f}%"
                        for stat in ("mean_abs", "coarse")) + ")"
            + (" [bounded patience fallback]" if patience_exhausted else ""))

    def _select_auto_statistic(self):
        """Owner D1: neither certified -> best behavior; one certified -> it; both -> 5-point margin."""
        mean_tuner = self._calib_tuners["mean_abs"]
        coarse_tuner = self._calib_tuners["coarse"]
        shares = {}
        for stat, tuner in (("mean_abs", mean_tuner), ("coarse", coarse_tuner)):
            summary = tuner.candidate_summary()
            # The selection margin is measured on ONE shared frame index set, not on each tuner's
            # own min_informative-filtered pairs.
            allowed = [row[stat] for row in self._calib_shared]
            share = (sum(1 for lr, ok in allowed if ok and tuner.chosen is not None
                         and lr <= tuner.chosen) / len(allowed)) if allowed else 0.0
            summary["shared_reuse_share"] = round(share, 4)
            self._auto_candidates[stat] = summary
            shares[stat] = share
        if mean_tuner.chosen is None and coarse_tuner.chosen is None:
            winner = "mean_abs"     # _apply_auto_gate_choice applies "best" (reuse OFF) / fast fallback
        elif mean_tuner.chosen is None:
            winner = "coarse"
        elif coarse_tuner.chosen is None:
            winner = "mean_abs"
        else:
            winner = "coarse" if shares["coarse"] - shares["mean_abs"] >= 0.05 else "mean_abs"
        return winner, shares

    def _disable_auto_selection(self, reason: str) -> None:
        """Non-destructive downgrade of dual 'auto' to mean_abs; keep the eligibility filter.

        Coverage, sampling config, tuners/gates and cross-frame buffers stay alive until the
        mean tuner settles and `_apply_auto_gate_choice` applies its choice; only then does
        `_release_auto_calibration` tear them down.
        """
        # Downgrade once per calibration: the eligibility filter keeps feeding eligible
        # no-RGB frames until the mean tuner settles, so repeated calls must not overwrite
        # the first reason or emit a downgrade line for every frame.
        if getattr(self, "_auto_mode", None) == "mean_abs_fallback":
            return
        self._auto_statistic_dual = False
        self._auto_dual_settled = True
        self._auto_mode = "mean_abs_fallback"
        self._auto_fallback_reason = reason
        self._auto_selected_statistic = "mean_abs"
        self._reuse_statistic_effective = "mean_abs"
        self.temporalReuse = self._calib_gates.get("mean_abs", self.temporalReuse)
        mean_tuner = self._calib_tuners.get("mean_abs")
        if mean_tuner is not None:
            mean_tuner.auto_settle = True
            self.autoTuner = mean_tuner
        log(f"auto gate: statistic 'auto' disabled ({reason}); falling back to mean_abs "
            "with the eligibility filter still active")

    def _release_auto_calibration(self) -> None:
        """Drop the losing gate/tuner and all shared calibration buffers once the switch is done."""
        if (getattr(self, "_calib_coverage", None) is not None
                and getattr(self, "_calib_sampling_summary", None) is None):
            self._snapshot_calibration_sampling()
        self._calib_gates = {}
        self._calib_tuners = {}
        self._calib_shared = []
        for name in ("_hr_rgb8", "_hr_history", "_lr_hist", "_hr_shift_steps",
                     "_accept_pixel", "_accept_emitted", "_accept_kernels",
                     "_calib_coverage", "_calib_prev_luma", "_calib_sampling_config"):
            if hasattr(self, name):
                delattr(self, name)

    def _apply_auto_gate_choice(self) -> None:
        """Apply the tuner's certification to the live gate, once it is ready.

        The tuner never ENABLES the per-pixel veto (`AutoGateTuner.veto` is None by design: on grainy film a
        single pixel above the threshold destroys reuse - see its own comment), so assigning `pixel_veto =
        tuner.veto` unconditionally also ERASED an explicit `--temporal_reuse_pixel_veto N`: the CLI lever was
        dead whenever auto tuning ran, which is the shipped default. The caller's veto now survives; the tuner
        may still impose one when it actually certified one of its own.
        """
        tuner = getattr(self, "autoTuner", None)
        if tuner is None or not tuner.ready:
            return
        if tuner.chosen is None:
            # quality preset "best": the tuner could not certify any threshold on this
            # content, so stop reusing frames entirely rather than pick the least-bad one
            log(tuner.stats())
            self.temporalReuse = None
            self.autoTuner = None
            self.temporalCorrection = None
            return
        self.temporalReuse.threshold = tuner.chosen
        if tuner.veto is not None:
            self.temporalReuse.pixel_veto = tuner.veto
        if tuner.chosen_chain:
            self.temporalReuse.max_chain = int(tuner.chosen_chain)
        log(tuner.stats())
        # Row (c) of rve-reuse-structural-gate: the pixel-scale number is reported as what it is - dust
        # dots and the scan's registration - beside the coarse one that decided. It is not a bar.
        if (getattr(self, "_accept_pixel", None)
                and self._effective_reuse_statistic() == "coarse"):
            stale = sorted(self._accept_pixel)
            total = len(stale)
            emitted = sorted(getattr(self, "_accept_emitted", []))
            tail = ""
            if emitted:
                tail = (f"; the EMISSION itself reads {emitted[len(emitted) // 2]:.3f}% median, "
                        f"{emitted[-1]:.3f}% worst")
            log(f"auto gate: at the PIXEL scale the stale frame reads {stale[total // 2]:.3f}% of pixels "
                f"above 8 levels (worst {stale[-1]:.3f}% over {total} samples){tail} - dust dots and the "
                f"scan's registration, which the coarse certification is built to ignore")

    def _reuse_picture(self, source_frame, lr_tensor):
        """The picture a REUSE emits: the cached one, NAMED by the source frame it stands for.

        The cached picture carries the pts of the frame it was rendered from. Emitting that name made the CFR filler
        read every reuse as a hole (`missing = round(delta*fps)-1`) and insert a held duplicate: measured on a
        493-frame CFR source with temporal reuse on - 630 output frames, 142 reuses, 137 extra, and a `.srcpts` that
        stepped BACKWARD 107 times. A queue item then ran to 26.276 s in its container while its content ended at
        20.395 s, and every seek past the real content had no frame to answer with (2026-12-03). The picture
        stands FOR this source moment, so this is its name.
        """
        from .utils.ReuseTime import stamp_reuse

        return stamp_reuse(source_frame, self._reuse_frame(lr_tensor))

    def _reuse_frame(self, lr_tensor):
        """The frame a reuse emits: the last rendered frame plus the correction for what changed.

        Falls back to the verbatim reference - exactly the old behaviour - whenever the corrector has no pair to
        work from (first frame, seek, a shape change) or raises. A correction must never be able to break a render.
        """
        cached = self._lastRenderedFrame
        if self.temporalCorrection is None or lr_tensor is None:
            return cached
        # the gate's geometry, applied before the photometric residual: the cached picture is moved onto this
        # frame first, so the residual is not asked to undo a sub-pixel wobble it can only approximate (and
        # so the drawing does not stay where the previous frame put it).
        shift = getattr(self.temporalReuse, "last_shift_step", (0.0, 0.0))
        if self.temporalReuseWarp and shift and (abs(shift[0]) + abs(shift[1]) > 0.0):
            try:
                self.temporalCorrection.align(float(shift[0]), float(shift[1]))
            except Exception as exc:      # geometry must never break a render either
                log(f"reuse alignment failed ({exc}); this reuse keeps the previous geometry")
        try:
            corrected = self.temporalCorrection.correct(lr_tensor)
        except Exception as exc:
            log(f"reuse correction failed ({exc}); reuses emit verbatim for the rest of this render")
            self.temporalCorrection = None
            return cached
        if corrected is None:
            return cached
        from .utils.frame import Frame
        frame = Frame(cached.backend, cached.width, cached.height, device=cached.device,
                      gpu_id=cached.gpu_id, hdr_mode=cached.hdr_mode, dtype=cached.dtype,
                      high_bitdepth=cached.high_bitdepth)
        frame.yuv10_output = cached.yuv10_output
        frame.yuv10_matrix = getattr(cached, "yuv10_matrix", "bt709")
        frame.yuv10_format = getattr(cached, "yuv10_format", "yuv420p10le")
        frame.yuv8_output = cached.yuv8_output
        frame.yuv8_matrix = getattr(cached, "yuv8_matrix", "bt709")
        frame.carry_identity_from(cached)
        # same stream as the correction's ops, so the ordering is preserved without a device barrier
        frame.set_frame_tensor(corrected, sync=False)
        return frame

    def _sample_fps(self, final: bool = False) -> None:
        """Append one ``(delivered frame, seconds)`` point to the run's speed series.

        The frame number comes from ``next_sample_frame``, i.e. from ``self._profile["frames"]`` - the ONE counter
        this loop increments per output frame it delivers (the increment at the end of the loop body) and the number
        the report publishes as ``run.frames``. It is deliberately NOT ``frames_rendered``: that one advances by
        ``ceilInterpolateFactor`` and again for every CFR hold copy the muxer's VFR fix inserts, so it counts pipe
        slots. The series was keyed on it until 2026-12-02 and counted 628 frames in a 493-frame run, inflating every
        window by 1.27x and turning a batch of held copies into a 135 fps "burst".

        Called once per delivered frame at most: the stride (``totalOutputFrames // 240``) decides whether this call
        stores anything, so a whole run costs ~240 appends. The clock is read ONLY when a sample is actually taken -
        one ``perf_counter()`` per sample, never one per frame - and the append itself is one tuple, which is far
        below the millisecond timings this loop already measures around it.

        ``final`` forces the last point in: the run's end is where a curve is most informative (the writer draining),
        and it is never on a stride boundary.
        """
        prof = getattr(self, "_profile", None)
        if prof is None:
            return
        frame = next_sample_frame(prof, final=final)
        if frame is None:
            return
        now = _perf_counter()
        origin = prof.get("fps_origin")
        if origin is None:
            prof["fps_origin"] = origin = now
        prof["fps_samples"].append((frame, now - origin))

    def _run_report(self) -> dict:
        """What ran, on what, and what each stage cost - the machine-readable twin of the log summary."""
        from .utils.Provenance import stamp
        prof = getattr(self, "_profile", None) or {}
        n = max(1, prof.get("frames", 0))
        gate = self.temporalReuse
        auto = getattr(self, "autoTuner", None)

        def per_frame(key):
            return round(prof.get(key, 0.0) / n, 3) if prof.get("frames") else None

        phases = {k: per_frame(k) for k in ("gate", "to_tensor", "up_wall", "infer", "model", "handover",
                                            "conv", "pack", "read", "frame")}
        named = sum(prof.get(k, 0.0) for k in ("gate", "up_wall", "read", "pack")) / n
        phases["unaccounted"] = round(prof.get("frame", 0.0) / n - named, 3) if prof.get("frames") else None
        trt_flavor = getattr(self, "trt_flavor", None)
        if trt_flavor is None and getattr(self, "backend", None) == "tensorrt":
            # --preflight auto with both stacks installed resolves the flavor at model load,
            # after Render.__init__; the report must still name the stack that actually ran.
            from .pytorch.trt_flavor import active_flavor
            trt_flavor = active_flavor()
        report = {
            "provenance": stamp(".", model=self.upscaleModel),
            "run": {"input": getattr(self, "inputFile", None), "output": getattr(self, "outputFile", None),
                    "backend": getattr(self, "backend", None), "model": self.upscaleModel,
                    "precision": str(getattr(self, "precision", "")), "frames": prof.get("frames"),
                    "trt_flavor": trt_flavor,
                    "preflight": getattr(self, "preflight", None)},
            "settings": {
                "temporal_reuse": self.temporalReuse is not None,
                "temporal_reuse_correction": bool(self.temporalReuseCorrection),
                "temporal_reuse_threshold": getattr(self, "temporalReuseThreshold", None),
                "temporal_reuse_max_chain": getattr(self, "temporalReuseMaxChain", None),
                "temporal_reuse_statistic": getattr(self, "temporalReuseStatistic", None),
                "temporal_reuse_statistic_effective": getattr(
                    self, "_reuse_statistic_effective", getattr(self, "temporalReuseStatistic", None)),
                "temporal_reuse_warp": bool(getattr(self, "temporalReuseWarp", False)),
                # the configured value is not what ran: the tuner overwrites the gate's threshold
                "temporal_reuse_threshold_effective": getattr(gate, "threshold", None) if gate else None,
                "int8_fit": getattr(self, "int8FitPreset", None),
                # The Best/Fast switch is a run setting like the fit it resolves to: the Properties window's
                # report rows read it from here (`queue_properties._REPORT_ROWS`), and without it the window
                # could only say "this run report does not record quality preset".
                "quality_preset": getattr(self, "qualityPreset", None),
            },
            "phases_ms_per_frame": phases,
            "gate": None if gate is None else {
                "processed": gate.processed, "reused": gate.reused,
                "reuse_pct": round(100.0 * gate.reused / gate.processed, 2) if gate.processed else None,
                "depth_histogram": dict(sorted(gate.depth_counts.items())),
                "vetoes": gate.vetoes, "scene_cuts": gate.scene_cuts,
                "registration_refusals": getattr(gate, "registration_refusals", None),
            },
            "autotuner": (
                None if auto is None and not getattr(self, "_auto_selected_statistic", None)
                else {
                    "chosen_threshold": getattr(auto, "chosen", None),
                    "chosen_chain": getattr(auto, "chosen_chain", None),
                    "stats": auto.stats() if auto is not None and hasattr(auto, "stats") else None,
                    "selected_statistic": (getattr(auto, "selected_statistic", None)
                                           or getattr(self, "_auto_selected_statistic", None)),
                    "candidates": dict(getattr(self, "_auto_candidates", {})),
                    "auto_mode": getattr(self, "_auto_mode", None),
                    "auto_fallback_reason": getattr(self, "_auto_fallback_reason", None),
                }
            ),
        }
        # The run's SPEED over time, not its average: the Properties window paints this curve instead of the
        # phase averages (which now ride on the chart's tooltip). Omitted entirely for a run that stored no
        # samples - the window says why rather than drawing an empty chart.
        series = fps_series(prof)
        if series is not None:
            report["fps_series"] = series
        sampling = getattr(self, "_calib_sampling_summary", None)
        if sampling is not None:
            if report["autotuner"] is None:
                report["calibration_sampling"] = dict(sampling)
            else:
                report["autotuner"]["calibration_sampling"] = dict(sampling)
        pre_scan = getattr(self, "_calib_pre_scan", None)
        if pre_scan is not None:
            if report["autotuner"] is None:
                report["pre_scan"] = dict(pre_scan)
            else:
                report["autotuner"]["pre_scan"] = dict(pre_scan)
        return report

    def _write_run_report(self) -> None:
        if not self.reportPath:
            return
        try:
            import json
            report = self._run_report()
            _report_dir = os.path.dirname(os.path.abspath(self.reportPath))
            os.makedirs(_report_dir, exist_ok=True)
            with open(self.reportPath, "w") as handle:
                json.dump(report, handle, indent=2)
            log(f"run report: {self.reportPath}")
        except Exception as exc:  # a report must never take a render down
            log(f"run report FAILED ({exc}); the render is unaffected")

    def _stream_media_time(self, frames_rendered: int) -> float | None:
        """The media time of the frame the loop is drawing, derived from the export's own counter.

        `frames_rendered` counts OUTPUT frames (it advances by the interpolation factor per input frame), so the input
        media time is `frames_rendered / (fps * interpolateFactor)`. None when the numbers are unusable - a wrong time
        is worse than a missing one, because the pane compares this against a seek request.
        """
        try:
            fps = float(self.fps)
            factor = float(getattr(self, "interpolateFactor", 1) or 1)
        except (TypeError, ValueError):
            return None
        if fps <= 0:
            return None
        return max(0.0, float(frames_rendered) / (fps * factor))

    def _write_status(self, frames_rendered, phase: int | None = None) -> None:
        """Write the render-status record the pane reads (`utils/DisplayChannel.StatusChannel`).

        Called once per rendered frame and on every phase change. The ETA/FPS here use the SAME clock and arithmetic
        as the log line (`InformationWriteOut.remaining_seconds` / `fps_rate`), so the pane and the log cannot
        disagree about how fast the render runs or how much is left. A detached channel is a no-op, and a failure in
        the slot must never take a render down - the log line is already written by its own path.
        """
        # Remembered here so the failure paths can report the frame the render actually reached: an exception
        # unwinds the loop's local counter, and a FAILED record that resets it to 0 is a second lie.
        self._frames_rendered = int(frames_rendered)
        channel = getattr(self, "statusChannel", None)
        if channel is None:
            return
        info = getattr(self, "informationHandler", None)
        frames_total = getattr(info, "totalOutputFrames", None)
        if frames_total is None:
            frames_total = getattr(self, "totalOutputFrames", 0)
        eta = ETA_UNSET
        fps = 0.0
        if info is not None:
            eta = info.remaining_seconds(frames_rendered)
            if frames_rendered > 0:
                # THE RATE IS A MEASUREMENT OF FRAMES, so it only moves when a frame does. A PHASE-ONLY write (the
                # FINALISING line after the last frame, the engine build, a status refresh) re-states the same frame
                # count, and dividing it by a clock that kept running made the pane's fps decay for the whole
                # finalise - the user's "а из чего там считается фпс уже после 100%? где-то секунд 5 ещё он что-то
                # там себе считает" (2026-12-02). The last value computed from real frames is reused instead.
                if int(frames_rendered) != getattr(self, "_fps_frames_at", None):
                    rate = getattr(info, "fps_rate", None)
                    if callable(rate):
                        # One shared clock for the log line, status record and UI.
                        self._fps_value = max(0.0, float(rate(frames_rendered)))
                    else:
                        elapsed = (info.elapsed_seconds() if hasattr(info, "elapsed_seconds")
                                   else time() - info.startTime)
                        self._fps_value = (float(frames_rendered) / float(elapsed)
                                           if elapsed > 0 else 0.0)
                    # Keep the FRACTION: the card and the queue cell format one decimal, and rounding here made
                    # that decimal a fake `.0` (measured 2026-12-14: backend rounded 7.4 -> 7.0 in the status block).
                    self._fps_frames_at = int(frames_rendered)
                fps = float(getattr(self, "_fps_value", 0.0))
        changes = {
            "frames_rendered": int(frames_rendered),
            "frames_total": int(frames_total or 0),
            "eta_seconds": float(eta),
            "fps": fps,
            # The reuse gate's own counters (it sees every frame - `temporalReuse.is_duplicate` above). Published
            # here because this is already the once-per-frame write the pane reads: a second timer would be another
            # clock to keep in step, and the pane would still have to join them. 0/0 when no gate runs, which the
            # running log line reads as "say nothing about reuse".
            "processed": int(getattr(getattr(self, "temporalReuse", None), "processed", 0) or 0),
            "reused": int(getattr(getattr(self, "temporalReuse", None), "reused", 0) or 0),
        }
        if phase is not None:
            changes["phase"] = int(phase)
        try:
            channel.set(**changes)
        except Exception:
            pass

    def _publish_display(self, frame, force: bool = False, time_s: float | None = None,
                         seek_generation: int | None = None, source_frame=None,
                         original_index: int | None = None) -> bool:
        """Offer this composited frame to the pane - with its original, when the loop has one; True when published.

        Bounded on purpose: at most one staged frame is in flight, and a normal render publishes at most
        every `RVE_DISPLAY_EVERY`-th rendered frame (default 1). `force` is the seek path - a requested
        frame is what the pane asked for, so it goes out even between the N-th frames.

        `source_frame` is the input frame this composite came from. The loop already holds both on the same
        iteration, so both are staged as ONE pair (`DisplayStager.submit_pair`) and published into ONE slot:
        the pane never has to decode the left half itself, and the two halves cannot come from different
        moments. A forced frame NEVER pairs - it was decoded outside the stream, so it has no source of its
        own moment to show, and pairing it with the newest streaming frame would be a lie.
        """
        channel, stager = self.displayChannel, self.displayStager
        if channel is None or stager is None or not channel.attached:
            return False
        if not force and not channel.wanted():
            # Nobody is following the stream: this is the whole cost of the channel when it is off. A FORCED picture is
            # not a stream frame - it answers a request the pane itself wrote, so the request is the proof that it is
            # listening. The byte is cleared the moment its transport holds (`may_want`), which is exactly when the
            # owner scrubs a paused picture; gating the answer on it spent the request's generation on a publish that
            # never happened (measured 2026-12-10: `wanted` 0, request taken, no picture, `watch-timeout`).
            return False
        if not force:
            self._displayCounter += 1
            if self._displayCounter % self.displayEvery:
                return False
        if force:
            # A requested frame is shown NOW, not one frame late: the pane is waiting on exactly this
            # picture, and there may be no further publish for seconds. Drain the in-flight frame (it is
            # superseded), stage the seek frame and wait for its copy - one D2H, on the seek path only.
            stager.take(force=True)
            if not stager.submit(frame, getattr(frame, "width", None), getattr(frame, "height", None),
                                 time_s=time_s):
                return False
            previous = stager.take(force=True)
            if previous is None:
                return False
            # The result alone: a forced frame answers the seek, and a pair drained from the in-flight slot belongs to
            # the streaming moment this frame replaced, so it is dropped rather than shown as this frame's partner.
            payload, _original, fmt, width, height, stamp, _index = _staged_picture(previous)
            # The generation this picture answers rides in the header: only the seek path has one, and the pane closes
            # the request on that identity, not on "the first picture with a media time".
            return channel.publish(payload, width, height, fmt=fmt, time_s=stamp,
                                   seek_generation=seek_generation)
        published = False
        previous = stager.take()
        if previous is not None:
            payload, original, fmt, width, height, stamp, index = _staged_picture(previous)
            published = channel.publish(payload, width, height, fmt=fmt, time_s=stamp,
                                        original=original, original_index=index)
        if not stager.busy():
            if source_frame is not None and hasattr(stager, "submit_pair"):
                stager.submit_pair(frame, source_frame, time_s=time_s, original_index=original_index)
            else:
                stager.submit(frame, getattr(frame, "width", None), getattr(frame, "height", None), time_s=time_s)
        return published

    def _apply_announced_box(self) -> None:
        """Fit the next frames into the box the pane last announced. A frame boundary, never mid-frame.

        The payload lives inside a preallocated slot and every publication names its own `width`/`height` in the frame
        header, so changing the box here is safe without the drain a real swapchain reallocation needs: a reader either
        gets the old box or the new one. The ANSWER matters as much as the request - if the pane asked for more than the
        slot holds, the log names both numbers instead of drifting silently.
        """
        box = getattr(self, "displayBox", None)
        stager = getattr(self, "displayStager", None)
        channel = getattr(self, "displayChannel", None)
        if box is None or stager is None or channel is None:
            return
        announced = box.pending()
        if announced is None:
            return
        generation, want_w, want_h = announced
        real_w, real_h = channel.fit_announced_box(want_w, want_h)
        stager.set_box(real_w, real_h)
        box.answer(generation, want_w, want_h, real_w, real_h)
        if (real_w, real_h) == (want_w, want_h):
            log(f"display: pane announced {want_w}x{want_h}; fitting it (generation {generation})")
        else:
            log(f"display: pane announced {want_w}x{want_h} but the block holds {real_w}x{real_h}; fitting that "
                f"(generation {generation}, slot {channel.slot_size} bytes)")

    def _note_written_pts(self, value) -> None:
        """Record the source time of one QUEUED picture, and make it readable NOW.

        The pane's tail follows the output file while it is being written; without a flushed line per picture it has no
        name for the pictures of the LIVE phase and falls back to the muxer's grid, where a CFR duplicate has no partner.
        A write failure drops the sidecar for this render (the pane then behaves as it did before), never the render.
        """
        self._out_src_pts.append(value)
        try:
            if self._names_handle is None:
                out = str(getattr(getattr(self, "writeBuffer", None), "outputFile", "") or "")
                if not out and not self.srcptsPath:
                    return
                self._names_path = self.srcptsPath or (out + ".srcpts")
                _names_dir = os.path.dirname(os.path.abspath(self._names_path))
                os.makedirs(_names_dir, exist_ok=True)
                self._names_handle = open(self._names_path, "w", encoding="utf-8")
            self._names_handle.write("" if value is None else f"{float(value):.6f}")
            self._names_handle.write("\n")
            self._names_handle.flush()
        except Exception:
            try:
                if self._names_handle is not None:
                    self._names_handle.close()
            except Exception:
                pass
            self._names_handle = None

    def _abort_early_reader(self, reason: str) -> None:
        """Tear down the prefetched reader after a failure before the render loop starts.

        The reader thread starts before model/engine setup so its child ffmpeg can decode
        during that long stretch. If setup raises, the reader's stdout pipe and child must be
        closed and reaped right here rather than left as an orphan or a daemon thread holding
        a live ffmpeg. The status slot gets its `Failed` byte before the caller's re-raise.
        """
        log(f"phase: failed: {reason}")
        self._write_status(getattr(self, "_frames_rendered", 0), phase=PHASE_FAILED)
        try:
            self._close_early_reader()
        except Exception as exc:
            log(f"early reader cleanup: {type(exc).__name__}: {exc}")

    def _close_early_reader(self) -> None:
        """Close the reader handle, join its daemon thread and reap/kill the child process."""
        buffer = getattr(self, "readBuffer", None)
        if buffer is None:
            return
        closer = getattr(buffer, "close", None)
        if callable(closer):
            closer()
        thread = getattr(self, "ffmpegReadThread", None) or getattr(buffer, "_reader_thread", None)
        if thread is not None and thread is not current_thread() and thread.is_alive():
            thread.join(timeout=5.0)
        process = getattr(buffer, "readProcess", None)
        if process is not None:
            try:
                if process.poll() is None:
                    process.kill()
            except Exception:
                pass
            try:
                process.wait(timeout=5.0)
            except Exception:
                pass

    def render(self):
        """Run the render loop and settle the status slot truthfully.

        A failing render used to end the process with the slot still saying `Rendering` (or `Finalising`):
        the guard in `utils.Util` ends the process, and nothing wrote a failed phase. The loop is wrapped
        here so the slot's last word is `Failed`, with the reason in the log, before the process goes.
        """
        frames_rendered = 0
        try:
            frames_rendered = self._render_loop()
            self._finish_render(frames_rendered)
        except BaseException as error:
            log(f"phase: failed: {type(error).__name__}: {error}")
            self._write_status(getattr(self, "_frames_rendered", frames_rendered), phase=PHASE_FAILED)
            self._close_early_reader()
            raise

    def _pipe_high_bitdepth(self) -> bool:
        return bool(getattr(self, "high_bitdepth", bool(getattr(self, "hdr_mode", False))))

    def _effective_pipe_pixel_format(self) -> str:
        forced = os.environ.get("RVE_PIPE")
        if forced:
            return str(forced).strip().lower()
        return str(getattr(self, "pipePixelFormat", None) or "").strip().lower()

    def _should_mark_pipe_frame(self) -> bool:
        # 10-bit upscaler frames already carry their own flags (and RVE_PIPE=rgb48le turns
        # them off deliberately), so the unconditional pass is for the 8-bit generic path
        # and for the existing no-upscaler call site.
        return (not self._pipe_high_bitdepth()) or (not getattr(self, "upscaleModel", None))

    def _model_output_geometry(self):
        scale = getattr(self, "modelScale", None)
        if not scale:
            scale = getattr(self, "upscaleTimes", 1) or 1
        width = int(getattr(self, "width", 0) or 0)
        height = int(getattr(self, "height", 0) or 0)
        try:
            return int(round(width * float(scale))), int(round(height * float(scale)))
        except (TypeError, ValueError):
            return width, height

    def _raw_frame_geometry_candidates(self):
        width = int(getattr(self, "width", 0) or 0)
        height = int(getattr(self, "height", 0) or 0)
        candidates = []
        if width > 0 and height > 0:
            candidates.append((width, height))
        for attribute in ("modelScale", "upscaleTimes", "override_upscale_scale"):
            scale = getattr(self, attribute, None)
            if not scale:
                continue
            try:
                pair = (int(round(width * float(scale))), int(round(height * float(scale))))
            except (TypeError, ValueError):
                continue
            if pair[0] > 0 and pair[1] > 0 and pair not in candidates:
                candidates.append(pair)
        return candidates

    def _infer_raw_frame_geometry(self, payload_bytes: int):
        for width, height in self._raw_frame_geometry_candidates():
            if payload_bytes == width * height * 3:
                return width, height
            if self._pipe_high_bitdepth() and payload_bytes == width * height * 6:
                return width, height
        return None

    def _raw_bytes_to_frame(self, payload, width, height, pts=None):
        from .utils.frame import Frame
        if not isinstance(payload, bytes):
            payload = bytes(payload)
        frame = Frame(
            backend="other",
            width=int(width),
            height=int(height),
            device=getattr(self, "device", "cpu"),
            gpu_id=0,
            hdr_mode=bool(getattr(self, "hdr_mode", False)),
            dtype=getattr(self, "precision", "float32"),
            high_bitdepth=self._pipe_high_bitdepth(),
        )
        frame.set_frame_bytes(payload)
        if pts is not None:
            frame.pts = pts
        return frame

    def _prepare_pipe_frame(self, frame, width=None, height=None, pts=None):
        """Wrap raw stage bytes with geometry and mark the frame for the writer's pipe.

        Every stage that can hand back raw RGB `bytes` (ncnn/directml upscalers or
        interpolators, a no-model loop) goes through here, so a yuv420p pipe never receives
        RGB bytes. A Frame keeps its object identity until the optional override resize.
        """
        if frame is None:
            return None
        if isinstance(frame, (bytes, bytearray, memoryview)):
            if width is None or height is None:
                inferred = self._infer_raw_frame_geometry(len(frame))
                if inferred is not None:
                    width, height = inferred
            if width is None or height is None:
                if self._effective_pipe_pixel_format() == "yuv420p":
                    raise ValueError(
                        f"raw {len(frame)}-byte frame payload on a yuv420p pipe has no "
                        f"known geometry for this render")
                return frame
            frame = self._raw_bytes_to_frame(frame, width, height, pts=pts)
        if not self._should_mark_pipe_frame():
            return frame
        return ensure_pipe_output_frame(
            frame,
            self._pipe_high_bitdepth(),
            getattr(self, "pipePixelFormat", None),
            getattr(self, "yuv10Matrix", "bt709"),
            getattr(self, "yuv8Matrix", "bt709"),
        )

    def _keep_held_payload(self, frame, payload):
        """The picture a CFR pad would repeat for the frame just queued, or None when it cannot be held.

        A non-pooled frame owns one fresh payload (bytes, or the numpy view returned by
        ``_raw_payload_bytes``) that the next frame never overwrites, so the SAME object can be retained
        with no copy. A pooled-output frame hands out a slot that the next frame rewrites, so only that
        path copies; the old unconditional ``bytes(...)`` doubled memory traffic on every frame whenever
        the PTS-gap probe could not answer.
        """
        if not getattr(self, "pooled_output", False):
            return payload
        try:
            now_payload = frame.get_frame_bytes() if type(frame) is not bytes else frame
            return now_payload if isinstance(now_payload, bytes) else bytes(now_payload)
        except Exception:
            return None

    def _render_loop(self) -> int:
        """Move frames from the reader to the writer until the reader is drained; return the frame count."""
        frames_rendered = 0
        # W4: bounded LR-guided pre-scan BEFORE the main loop, so one settle/switch happens
        # before the first reuse and probe frames never become the reuse reference/cache.
        # The slot stays on Preparing (and the log has not announced Rendering yet): opening
        # probe readers and calibrating is preparation, not frame rendering.
        if getattr(self, "_auto_statistic_dual", False) and not getattr(self, "_calib_pre_scan_tried", False):
            try:
                self._run_calibration_pre_scan()
            except Exception as exc:
                log(f"auto gate: calibration pre-scan failed ({exc}); streaming calibration remains active")
                self._pre_scan_fallback(f"pre_scan_failed: {exc}")
        # The engines are built, probes/pre-scan are settled and the reader/writer are up: this thread only
        # moves frames now. The FPS/ETA clock starts here, after preparation, not when the writer object was built
        # ~15 s earlier with the probes.
        info = getattr(self, "informationHandler", None)
        begin_rendering = getattr(info, "begin_rendering", None)
        if callable(begin_rendering):
            begin_rendering()
        self._write_status(0, phase=PHASE_RENDERING)
        log("Rendering")
        # GPU air (2026-12-07): no per-process GPU quota exists, so a continuous render starves the desktop.
        # Off unless RVE_GPU_YIELD_PERCENT is set; the share of each frame's own time is slept AFTER the frame is
        # written, so no picture or timestamp can move. See `utils/GpuPacing.py`.
        from .utils.GpuPacing import pace as pace_gpu, yield_percent

        yield_share = yield_percent()
        if yield_share > 0:
            log(f"pacing: yielding {yield_share:g}% of each frame's processing time to the desktop")
        """
        from viztracer import VizTracer
        tracer = VizTracer()
        tracer.start()
        from pyinstrument import Profiler
        profiler = Profiler()
        profiler.start()
        """

        # The loop's OWN wall clock, taken here instead of inferred from the first frame's timestamp: the two
        # disagreed by ~1.2 ms/frame on 2026-12-07 and the accounting line's "unaccounted" inherited it.
        _t_loop0 = _perf_counter()
        while True:
            # The pane's box announcement is answered in BOTH states: it only re-fits a slot the pane owns and a
            # PAUSED render is exactly when the user resizes the pane. It used to sit inside `if not paused`, so a
            # paused render ignored it and the full-resolution picture only appeared after the render was prodded
            # back to life (measured 2026-12-10). A seek is NOT answered here any more: the pane reads the frame
            # this loop WROTE from the output file, so no decode or model pass may run inside the export loop.
            self._apply_announced_box()
            if not self.informationHandler.get_is_paused():
                _t_read = _perf_counter()
                frame = self._take_frame()
                if isinstance(frame, (bytes, bytearray, memoryview)):
                    frame = self._raw_bytes_to_frame(
                        frame, getattr(self, "width", 0), getattr(self, "height", 0))
                #: The SOURCE of this output frame, captured before any model touches `frame`: the pair's original
                #: half travels with the display publication (`_publish_display`), so the compare needs no second block.
                source_frame = frame
                _read_ms = (_perf_counter() - _t_read) * 1000.0
                #self.write_bytes_to_cv2_frame_debug(frame)
                if frame is None:
                    pending = getattr(self.upscaleOption, "flush", None)
                    if pending is not None:
                        for f in pending():
                            if f is None:
                                continue
                            f = self._prepare_pipe_frame(f)
                            self.informationHandler.setFramesRendered(frames_rendered)
                            payload = (f if isinstance(f, (bytes, bytearray, memoryview))
                                       else f.get_frame_bytes())
                            self.writeBuffer.writeQueue.put(payload)
                            self._note_written_pts(self._last_source_pts)
                            frames_rendered += int(self.ceilInterpolateFactor)
                    self.informationHandler.stopWriting()
                    # The reader is drained; the writer may still be flushing. Say so instead of leaving
                    # "Rendering" on the pane until the process exits.
                    self._write_status(frames_rendered, phase=PHASE_FINALISING)
                    self._sample_fps(final=True)
                    break

                _t_frame = _perf_counter()
                _t_up_end = None
                if not hasattr(self, "_profile"):
                    self._profile = {"frames": 0, "gate": 0.0, "infer": 0.0, "conv": 0.0,
                                     "frame": 0.0, "to_tensor": 0.0,
                                     # the three stages the old line did NOT name, which is why the
                                     # frame total sat above its own parts by 6.2 ms on 2026-11-18
                                     # (rve-frame-accounting-2026-11-19)
                                     "up_wall": 0.0, "pack": 0.0, "status": 0.0, "between": 0.0, "wait_copy": 0.0, "corr": 0.0, "tuner": 0.0, "pre_gate": 0.0, "tail": 0.0,
                                     # the run's speed curve (`utils.FpsSeries`): sparse samples and the
                                     # clock they are measured from - the profile's start, so the first
                                     # window has a real span instead of a zero-length one. The sample's
                                     # frame number is `frames` below (one per delivered frame), NEVER
                                     # `frames_rendered` (pipe slots: 628 in a 493-frame run, 2026-12-02).
                                     "fps_samples": [], "fps_origin": _t_frame,
                                     "fps_stride": sample_stride(getattr(self, "totalOutputFrames", 0))}
                controller = getattr(self, "_reuseController", None)
                top_decided = False
                top_reuse = False
                top_frame_tensor = None
                top_to_tensor_ms = 0.0
                top_gate_ms = 0.0
                if (controller is not None and self.temporalReuse is not None
                        and self.upscaleModel and not self.extraRestorationModels
                        and not self.interpolateModel):
                    # W3/D4: one gate decision per source frame immediately after acquisition,
                    # before any later processing stage. On the shipped upscale-only path a reuse
                    # jumps straight to the shared display/status/queue tail below; on a miss the
                    # existing order (restoration -> upscale -> seed -> calibration) is unchanged.
                    _t_conv = _perf_counter()
                    top_frame_tensor = source_frame.get_frame_tensor()
                    top_to_tensor_ms = (_perf_counter() - _t_conv) * 1000.0
                    _t_gate_top = _perf_counter()
                    calibrating = self.autoTuner is not None and not self.autoTuner.ready
                    top_reuse = controller.decide(
                        source_frame, top_frame_tensor,
                        calibrating=calibrating,
                        dual_gates=(getattr(self, "_calib_gates", None)
                                    if getattr(self, "_auto_statistic_dual", False) else None),
                    )
                    top_gate_ms = (_perf_counter() - _t_gate_top) * 1000.0
                    top_decided = True
                    if top_reuse:
                        frame = controller.emit(source_frame, top_frame_tensor)
                if top_decided:
                    self._profile["to_tensor"] += top_to_tensor_ms
                    self._profile["gate"] += top_gate_ms

                if not top_reuse:
                    for extraRestoration in self.extraRestorationModels:
                        restored_pts = getattr(frame, "pts", None)
                        frame = extraRestoration(frame)
                        if isinstance(frame, (bytes, bytearray, memoryview)):
                            inferred = self._infer_raw_frame_geometry(len(frame))
                            if inferred is not None:
                                frame = self._raw_bytes_to_frame(
                                    frame, inferred[0], inferred[1], pts=restored_pts)

                    if self.interpolateModel:
                        sceneDetect = self.sceneDetect.detect(frame)
                        interpolated_frames = self.interpolateOption(
                            img1=frame,
                            transition=sceneDetect,
                        )
                        if not interpolated_frames:
                            # Nothing more to interpolate: end the render through the normal close path instead of
                            # returning from inside the loop, which left the writer's pipe and the slot unattended.
                            return frames_rendered
                    
                        for interpolated_frame in interpolated_frames:
                            frame_pts = getattr(interpolated_frame, "pts", None)
                            if isinstance(interpolated_frame, (bytes, bytearray, memoryview)):
                                interpolated_frame = self._raw_bytes_to_frame(
                                    interpolated_frame,
                                    getattr(self, "width", 0),
                                    getattr(self, "height", 0),
                                    pts=frame_pts,
                                )
                            if self.upscaleModel:
                                interpolated_frame = self.upscaleOption(
                                    interpolated_frame
                                )
                                if isinstance(interpolated_frame, (bytes, bytearray, memoryview)):
                                    out_w, out_h = self._model_output_geometry()
                                    interpolated_frame = self._raw_bytes_to_frame(
                                        interpolated_frame, out_w, out_h, pts=frame_pts)
                                interpolated_frame = self._prepare_pipe_frame(
                                    interpolated_frame)
                            else:
                                interpolated_frame = self._prepare_pipe_frame(
                                    interpolated_frame,
                                    getattr(self, "width", None),
                                    getattr(self, "height", None),
                                    pts=frame_pts,
                                )
                            if self.override_upscale_scale:
                                interpolated_frame = resize_frame_bytes(
                                    interpolated_frame,
                                    target_width=self.width * self.override_upscale_scale,
                                    target_height=self.height * self.override_upscale_scale,
                                    path="RenderVideo.render:interpolated-frame override_upscale_scale",
                                )
                            self.informationHandler.setFramesRendered(frames_rendered)
                            self.writeBuffer.writeQueue.put(interpolated_frame.get_frame_bytes() if type(interpolated_frame) != bytes else interpolated_frame)
                            self._note_written_pts(getattr(frame, "pts", self._last_source_pts))
                
                

                    _t_gate = _perf_counter()
                    if not top_decided:
                        _t_frame = _perf_counter()
                    self._profile["pre_gate"] = self._profile.get("pre_gate", 0.0) + (_t_gate - _t_frame) * 1000.0
                    if self.upscaleModel:
                        if top_decided:
                            # `decide` already ran once at the top of this source frame; on a miss
                            # fall straight through to the fresh model path below.
                            frame_tensor = top_frame_tensor
                            reuse = False
                        else:
                            # Configurations with extra restoration models keep the gate AFTER
                            # restoration so its statistics see the same LR domain as before.
                            # during auto calibration every frame is rendered: otherwise the tuner only
                            # ever sees frames that were already "changed", which biases it towards high
                            # thresholds (measured on film: a noise floor of 74 levels out of a calm scene)
                            calibrating = self.autoTuner is not None and not self.autoTuner.ready
                            # The gate is the first consumer of the frame, so `get_frame_tensor()`
                            # here also pays the input conversion (for the 10-bit path: 12.4 MB upload
                            # plus the GPU colour stage). Timing the call separately keeps the gate's
                            # own cost from absorbing it - measured standalone at 0.80 ms, against
                            # 4.3 ms for the whole stage in this profile.
                            _t_conv = _perf_counter()
                            frame_tensor = frame.get_frame_tensor() if self.temporalReuse is not None else None
                            self._profile["to_tensor"] += (_perf_counter() - _t_conv) * 1000.0
                            reuse = (
                                self.temporalReuse is not None
                                and not calibrating
                                and self.temporalReuse.is_duplicate(frame_tensor)
                            )
                            if calibrating:
                                # still advance the gate's own state so it has a reference afterwards;
                                # in "auto" both candidates consume the same frame_tensor once with
                                # force_miss=True, so both references equal the last rendered frame
                                if self._auto_statistic_dual:
                                    for gate in self._calib_gates.values():
                                        gate.is_duplicate(frame_tensor, force_miss=True)
                                else:
                                    self.temporalReuse.is_duplicate(frame_tensor)
                            self._profile["gate"] += (_perf_counter() - _t_gate) * 1000.0
                        if reuse and self._lastRenderedFrame is not None:
                            # The gate only decides *whether*. What is emitted is the last rendered
                            # frame plus the correction for what changed since - verbatim when the
                            # corrector has no pair to work from (first frame, seek, shape change).
                            #
                            # THE PICTURE STANDS FOR **THIS** SOURCE FRAME, so it must be NAMED by this frame's pts. The
                            # cached picture carries the pts of the frame it was rendered from, and emitting that name made
                            # the CFR filler below read every reuse as a hole (`missing = round(delta*fps)-1`) and insert a
                            # held duplicate for it: 493 source frames -> 630 output frames, 142 reuses -> 137 extra, a
                            # `.srcpts` that stepped BACKWARD 107 times, and a queue item whose container ran to 26.276 s
                            # while its content ended at 20.395 s - so every seek past the real content was unanswerable
                            # (2026-12-03, seeking did not work at all). One name fixes the count, the sidecar and
                            # the seek at once.
                            frame = self._reuse_picture(frame, frame_tensor)
                        else:
                            # ORDER THE PREVIOUS COPY BEFORE THIS BODY. The body writes into buffers it reuses across
                            # frames (`Int8Body._int8_buffers`), and the previous frame's payload copy is asynchronous, so
                            # without this the copy and this body race. The upload overlap removed the 1.9 ms host stall
                            # that used to pace them, and one frame in ~96 came out wrong (frame-upload.txt).
                            _t_wait = _perf_counter()
                            _prev = getattr(self, "_prev_payload_event", None)
                            if _prev is not None:
                                self._prev_payload_event = None
                                # ON THE BODY'S STREAM, not on the render thread's current one: the body runs on
                                # `upscaleOption.stream`, and an event wait issued on the default stream says nothing
                                # about that stream - which is why the first version of this wait changed nothing.
                                _body_stream = getattr(getattr(self, "upscaleOption", None), "stream", None)
                                try:
                                    if _body_stream is not None:
                                        _body_stream.wait_event(_prev)
                                    else:
                                        torch.cuda.current_stream().wait_event(_prev)
                                except Exception:
                                    pass
                            self._profile["wait_copy"] = self._profile.get("wait_copy", 0.0) + \
                                (_perf_counter() - _t_wait) * 1000.0
                            _t_up = _perf_counter()
                            source_pts_after_model = getattr(frame, "pts", None)
                            frame = self.upscaleOption(
                                frame
                            )
                            if frame is None:
                                # pipelined inference: this frame will come out a call later
                                continue
                            if isinstance(frame, (bytes, bytearray, memoryview)):
                                out_w, out_h = self._model_output_geometry()
                                frame = self._raw_bytes_to_frame(
                                    frame, out_w, out_h, pts=source_pts_after_model)
                            self._profile["up_wall"] += (_perf_counter() - _t_up) * 1000.0
                            _t_up_end = _perf_counter()
                            _t_opt = _perf_counter()
                            if self.temporalCorrection is not None and frame_tensor is not None:
                                try:
                                    # the model output is the pair a later reuse starts from; not copied
                                    seed_hr = getattr(frame, "_tensor", None)
                                    if seed_hr is None:
                                        seed_hr = frame.get_frame_tensor()
                                    # the payload corrector needs the luma matrix the tail wrote with (bt709 SDR /
                                    # bt2020 HDR / bt601 8-bit); image pairs ignore it
                                    self.temporalCorrection.payload_matrix = frame_payload_matrix(frame)
                                    if not controller.seed(frame, frame_tensor, seed_hr):
                                        self.temporalCorrection = None  # packed yuv payload: not a pair, it said why
                                except Exception as _corr_exc:      # never let the correction break a render
                                    log(f"reuse correction: seeding failed ({_corr_exc}); reuses emit verbatim")
                                    self.temporalCorrection = None
                            elif controller is not None:
                                controller.remember(frame, frame_tensor)
                            self._profile["corr"] = self._profile.get("corr", 0.0) + (_perf_counter() - _t_opt) * 1000.0
                            _t_opt = _perf_counter()
                            if self.autoTuner is not None and not self.autoTuner.ready:
                                try:
                                    self._calibrate_gate(frame, frame_tensor)
                                except Exception as _calib_exc:
                                    # a calibration failure costs the tuning, never the render: the thread died here
                                    # once and the writer waited for frames that would never come
                                    log(f"auto gate: calibration failed ({_calib_exc}); keeping the configured "
                                        f"threshold for the rest of this render")
                                    self.autoTuner = None
                                    self._auto_statistic_dual = False
                                    self._release_auto_calibration()
                            self._profile["tuner"] = self._profile.get("tuner", 0.0) + (_perf_counter() - _t_opt) * 1000.0
                
                
                
                # The composited frame, offered to the pane BEFORE the override resize: that call returns
                # raw pipe bytes, and the display channel speaks RGB888 only. The media time is DERIVED from the
                # export's own frame counter (`frames_rendered` counts output frames, so the interpolation factor
                # divides it out): an unnamed picture cannot be checked against a seek, and leaving it unnamed hid
                # which frame the render actually drew (2026-11-24).
                frame = self._prepare_pipe_frame(
                    frame,
                    None if self.upscaleModel else getattr(self, "width", None),
                    None if self.upscaleModel else getattr(self, "height", None),
                )
                source_pts = getattr(frame, "pts", None)
                named = float(source_pts) if (self.stamped_frames and source_pts is not None) else \
                    self._stream_media_time(frames_rendered)
                # The identity the pane will show, in the numbers the compare can be checked against: the source time the
                # picture carries AND the `.srcpts` line it was written to. A "one frame behind" claim is only decidable
                # when both sides print their index, so the publish says what it just drew (2026-11-25).
                if self._displayCounter % 24 == 1:
                    log(f"display: drew source frame {frames_rendered} named {named:.3f}s"
                        f"{'' if source_pts is None else f' (pts {source_pts:.3f}s)'}")
                # The pair's index is the `.srcpts` line of THIS base picture, not the pipe-slot counter
                # `frames_rendered`: with interpolation the F-1 interpolated pictures were queued (and named) before
                # this one, so its line is the next ordinal `_note_written_pts` will append - `len(_out_src_pts)`.
                # At F == 1 the two agree.
                self._publish_display(frame, time_s=named, source_frame=source_frame,
                                      original_index=len(self._out_src_pts))

                if self.override_upscale_scale:
                    # Source geometry comes from the frame the upscaler returned, never from
                    # `width * modelScale`: on `4xNomos8k_span_otf_weak_no_update_params.pth` the
                    # frame came back at 2x (320x240) while the descriptor claimed 4x (640x480), and
                    # the old call fed that payload to a 640x480 reshape - an opaque reshape error,
                    # then a dead render thread (2026-11-22). A frame whose payload disagrees with
                    # its own geometry now raises a named ValueError instead.
                    #
                    # The SDR pipes emit packed planar YUV (`yuv8_output` / `yuv10_output`), so the
                    # resize is plane-wise there (`resize_yuv420_bytes`): Y to the override size and
                    # each chroma plane to its half, in the packing the writer's `-pix_fmt` names.
                    # `RVE_OVERRIDE_YUV=0` restores the old refusal for an A/B on the merge.
                    frame = resize_frame_bytes(
                        frame,
                        target_width=self.width * self.override_upscale_scale,
                        target_height=self.height * self.override_upscale_scale,
                        path="RenderVideo.render:override_upscale_scale",
                    )

                
                if type(frame) is not bytes and getattr(self, "pooled_output", False):
                    frame.pooled_output = True
                self.informationHandler.setFramesRendered(frames_rendered)
                _t_pack = _perf_counter()
                if _t_up_end is not None:
                    # The span between the model returning and the pack starting: display publication, the override
                    # resize, the tuner, the reuse correction. It was inside the profile's "unaccounted" remainder.
                    self._profile["between"] = self._profile.get("between", 0.0) + (_t_pack - _t_up_end) * 1000.0
                if type(frame) is not bytes and getattr(frame, "pooled_output", False):
                    # acquire the pinned slot and fill it (blocks if the writer is a whole
                    # pool behind - it never overwrites a payload still being written)
                    frame.get_frame_bytes()
                    payload = frame
                else:
                    payload = frame.get_frame_bytes() if type(frame) != bytes else frame
                # The line used to be one number, and it has two different causes inside it: producing the payload
                # (the host copy) and handing it to the writer, which BLOCKS when the queue is full. Splitting the
                # clock here is what tells back-pressure apart from a slow copy instead of guessing from a total
                # (row rve-frame-pack-queue-2026-12-07; the copy alone is 2.10-2.16 ms, page frame-pack-queue.txt).
                _t_pack_copy = _perf_counter()
                self.writeBuffer.writeQueue.put(payload)
                self._note_written_pts(getattr(frame, "pts", None))
                # The pool records `_payload_event` when it fills the slot; carrying it into the next iteration is
                # what lets the next body wait for this copy (see the wait above).
                self._prev_payload_event = getattr(payload, "_payload_event", None)
                _t_pack_put = _perf_counter()
                self._profile["copy"] = self._profile.get("copy", 0.0) + (_t_pack_copy - _t_pack) * 1000.0
                self._profile["queue"] = self._profile.get("queue", 0.0) + (_t_pack_put - _t_pack_copy) * 1000.0
                self._profile["pack"] += (_t_pack_put - _t_pack) * 1000.0
                if self.stamped_frames:
                    # The pipe is VFR in this mode (a real frame per container frame), so a PTS gap would shorten the
                    # export. The muxer's CFR insertion is rebuilt here, where the gap is KNOWN: hold the previous
                    # picture for the missing slots. `_last_payload` is a copy because a pooled frame's slot is
                    # overwritten by the next frame before this point.
                    pts_now = getattr(frame, "pts", None)
                    if pts_now is not None and self._last_source_pts is not None:
                        try:
                            missing = int(round((float(pts_now) - float(self._last_source_pts)) * float(self.fps))) - 1
                        except (TypeError, ValueError, ZeroDivisionError):
                            missing = 0
                        if missing > 0 and self._last_payload is not None:
                            for _ in range(min(missing, 240)):
                                self.writeBuffer.writeQueue.put(self._last_payload)
                                # a HELD picture carries the source time of the frame it holds
                                self._note_written_pts(self._last_source_pts)
                                frames_rendered += int(self.ceilInterpolateFactor)
                                self._write_status(frames_rendered)
                    if pts_now is not None:
                        self._last_source_pts = float(pts_now)
                    if self._source_has_gaps is False:
                        # A source whose timestamps never jump can never need a held picture: the `missing` above is
                        # always 0. Skipping the capture is what removes 1.42 ms/frame from a gap-free render, and it
                        # cannot change the output - the pad block never runs (frame-upload.txt).
                        self._last_payload = None
                    else:
                        self._last_payload = self._keep_held_payload(frame, payload)
                frames_rendered += int(self.ceilInterpolateFactor)
                # Once per rendered frame: the counters, ETA and FPS the pane shows, beside the log line
                # the information thread keeps printing (the slot never replaces it). TIMED since 2026-12-07:
                # it ran on every frame and no stage in the profile named it, so it sat inside the line's
                # "unaccounted" remainder - the one number the frame budget could not explain.
                _t_status = _perf_counter()
                self._write_status(frames_rendered)
                self._profile["status"] += (_perf_counter() - _t_status) * 1000.0
                if not hasattr(self, "_t_first_frame"):
                    self._t_first_frame = _time.time()
                    if self._phases.first("first-frame"):
                        log(f"startup: first frame enqueued {process_uptime():.2f} s "
                            f"after process start (Util import; interpreter, engine, ffmpeg/NVENC init)")
                if (self.temporalReuse is not None and hasattr(self, "_profile")
                        and self._profile["frames"] % 250 == 0):
                    # visible during the render, not only in the summary: a cancelled encode used to say nothing.
                    # Bounded to one line per second of wall clock - the old every-250-frames cadence printed
                    # ~4 lines/s on a fast clip and nothing for a minute on a slow one.
                    if self._progress.allow():
                        log("reuse: " + self.temporalReuse.progress())
                self._profile["tail"] = self._profile.get("tail", 0.0) + (_perf_counter() - _t_pack_put) * 1000.0
                if hasattr(self, "_profile"):
                    # THE frame counter of the whole report: one per output frame this loop delivered, the number
                    # `run.frames` publishes, the divisor of every `phases_ms_per_frame` entry, and the x axis of
                    # the speed curve sampled just below. `frames_rendered` (above) is the writer's slot counter -
                    # it moves by `ceilInterpolateFactor` and by every CFR hold, so it must never reach this axis.
                    self._profile["frames"] += 1
                    self._profile["frame"] += (_perf_counter() - _t_frame) * 1000.0
                    self._profile["read"] = self._profile.get("read", 0.0) + _read_ms
                    up = getattr(self, "upscaleOption", None)
                    # only count frames that actually ran the model: a reused frame leaves
                    # the previous value in place, which used to double-count
                    self._profile["infer"] += getattr(up, "last_inference_ms", 0.0)
                    self._profile["conv"] += getattr(up, "last_convert_ms", 0.0)
                    self._profile["model"] = self._profile.get("model", 0.0) + getattr(
                        up, "last_model_ms", 0.0)
                    self._profile["handover"] = self._profile.get("handover", 0.0) + getattr(
                        up, "last_frame_ms", 0.0)
                    try:
                        up.last_inference_ms = 0.0
                        up.last_convert_ms = 0.0
                        up.last_model_ms = 0.0
                        up.last_frame_ms = 0.0
                    except Exception:
                        pass
                # The speed curve's sparse point for the frame just counted (one tuple per `fps_stride` frames).
                # AFTER the increment on purpose: the sampler reads that counter, so the curve's x axis and
                # `run.frames` are the same number by construction, not by two counters agreeing.
                self._sample_fps()
                if yield_share > 0:
                    pace_gpu(_perf_counter() - _t_frame)
            else:
                # 50 ms, not a second: a paused render still has to answer the pane inside its watch deadline
                # (`SEEK_DEADLINE_S` = 1.5 s), and one wake per 50 ms costs nothing next to a paused render.
                sleep(0.05)
        self._loop_wall_s = _perf_counter() - _t_loop0
        self._loop_iters = int(getattr(self, "_profile", {}).get("frames", 0))
        return frames_rendered

    def _finish_render(self, frames_rendered: int) -> None:
        """After the reader drained: log the summary, write the report, close the encoder, release the blocks."""
        # MONOTONIC, not `_time.time()`: on 2026-12-07 the wall-clock form read 16.82 s for a loop that took
        # 17.436 s by `_perf_counter()` - 0.62 s, 1.24 ms/frame - and that difference is exactly what the profile's
        # "unaccounted" remainder had been carrying. A clock that can step is not a duration.
        loop_wall = getattr(self, "_loop_wall_s", 0.0)
        if self._phases.first("render-loop") and loop_wall > 0.0:
            log(f"render loop: {loop_wall:.2f} s for {frames_rendered} frames "
                f"({1000.0 * loop_wall / max(1, frames_rendered):.2f} ms/frame), "
                f"total {process_uptime():.2f} s since process start (Util import)")
        if self.temporalReuse is not None:
            log(self.temporalReuse.stats())
        if getattr(self, "autoTuner", None) is not None:
            log(self.autoTuner.stats())
        prof = getattr(self, "_profile", None)
        if prof and prof["frames"]:
            n = prof["frames"]
            named = (prof["gate"] + prof.get("up_wall", 0.0) + prof.get("read", 0.0)
                     + prof.get("pack", 0.0) + prof.get("status", 0.0) + prof.get("between", 0.0)
                     + prof.get("wait_copy", 0.0) + prof.get("corr", 0.0) + prof.get("tuner", 0.0)
                     + prof.get("pre_gate", 0.0) + prof.get("tail", 0.0))
            try:
                from .utils.frame import Frame as _FrameCls
                log(f"upload overlap stats: conversions {getattr(_FrameCls, 'conversions', 0)} over {n} frames, "
                    f"prefetch hits {getattr(_FrameCls, 'prefetch_hits', 0)}", level=LEVEL_DEBUG)
            except Exception:
                pass
            log(f"profile over {n} frames: gate {prof['gate']/n:.2f} ms "
                f"(input to tensor {prof.get('to_tensor', 0.0)/n:.2f}), "
                f"model wall {prof.get('up_wall', 0.0)/n:.2f} ms "
                f"(self-reported {prof['infer']/n:.2f}, engine {prof.get('model', 0.0)/n:.2f}, "
                f"frame handover {prof.get('handover', 0.0)/n:.2f}), "
                f"input convert {prof['conv']/n:.2f} ms, "
                f"pack+queue {prof.get('pack', 0.0)/n:.2f} ms, "
                f"pack copy {prof.get('copy', 0.0)/n:.2f} ms, queue wait {prof.get('queue', 0.0)/n:.2f} ms, "
                f"read wait {prof.get('read', 0.0)/n:.2f} ms, "
                f"named {(named/n):.2f} of frame total {prof['frame']/n:.2f} ms, "
                f"loop wall {getattr(self, '_loop_wall_s', 0.0):.3f} s over "
                f"{getattr(self, '_loop_iters', 0)} iterations = "
                f"{1000.0 * getattr(self, '_loop_wall_s', 0.0) / max(1, getattr(self, '_loop_iters', 0)):.2f} ms/iteration, "
                f"unaccounted {(prof['frame'] - named)/n:.2f} ms, "
                f"status write {prof.get('status', 0.0)/n:.2f} ms, "
                f"between model and pack {prof.get('between', 0.0)/n:.2f} ms, "
                f"wait for the previous payload copy {prof.get('wait_copy', 0.0)/n:.2f} ms, "
                f"reuse correction {prof.get('corr', 0.0)/n:.2f} ms, tuner {prof.get('tuner', 0.0)/n:.2f} ms, "
                f"pre-gate {prof.get('pre_gate', 0.0)/n:.2f} ms, tail after pack {prof.get('tail', 0.0)/n:.2f} ms",
                level=LEVEL_DEBUG)
        if self.upscaleModel and getattr(self, "tileReuse", False):
            up = getattr(self, "upscaleOption", None)
            tu = getattr(up, "tile_upscaler", None)
            if tu is not None:
                log(tu.stats())
        self._record_gpu_profile()
        self._write_run_report()
        # The names go down BEFORE the sentinel: every picture has been queued by here, and a reader that opens the
        # sidecar while the writer is still flushing finds a complete list rather than a truncated one.
        try:
            if self._names_handle is not None:
                self._names_handle.close()
                self._names_handle = None
                log(f"frame names: {len(self._out_src_pts)} pictures named by their source time -> {self._names_path}")
        except Exception as exc:
            log(f"frame names: not closed ({exc})")
        self._close_encoder_and_settle(frames_rendered)
        # Detach the GUI-owned blocks: closing never unlinks a segment we did not create. A block the
        # backend created as a fallback (the window had not attached yet) is removed by close().
        for _block in (self.displayChannel, getattr(self, "statusChannel", None)):
            if _block is not None:
                try:
                    _block.close()
                except Exception:
                    pass
        """
        tracer.stop()
        tracer.save()
        profiler.stop()
        print(profiler.output_text(unicode=True, color=True))
        """

    def _gpu_profile_read_path(self) -> str | None:
        """Read path for the gpu profile: the contract file, or the legacy root file as a read-only fallback.

        W3 writes only to `gpu_profile_path` (the `<state>/gpu-profile.json` the frontend passed);
        an existing `gpu-profile.json` beside settings is still consulted when the new file is absent,
        with no migration or deletion of the old file.
        """
        path = getattr(self, "gpu_profile_path", None)
        if path and os.path.isfile(path):
            return path
        legacy = os.path.join(self.cwd, GPU_PROFILE_FILENAME)
        if path and os.path.abspath(path) != os.path.abspath(legacy) and os.path.isfile(legacy):
            return legacy
        return path

    def _record_gpu_profile(self) -> None:
        """Record this render's real build/runtime measurements locally; never fails the render."""
        if getattr(self, "backend", None) != "tensorrt":
            return
        try:
            from .pytorch.trt_runtime_select import (
                ms_per_frame_from_phases,
                record_render_measurements,
            )

            prof = getattr(self, "_profile", None) or {}
            frames = prof.get("frames", 0) or 0
            phases = {}
            if frames:
                for key in ("model", "up_wall"):
                    phases[key] = round(prof.get(key, 0.0) / frames, 3)
            ms_per_frame = ms_per_frame_from_phases(phases)
            upscale = getattr(self, "upscaleOption", None)
            interpolate = getattr(self, "interpolateOption", None)
            components = []
            for wrapper in (upscale, interpolate):
                if wrapper is None:
                    continue
                getter = getattr(wrapper, "trt_profile_measurement", None)
                if not callable(getter):
                    continue
                try:
                    meta = getter()
                except Exception:
                    meta = None
                if not isinstance(meta, Mapping):
                    continue
                component = dict(meta)
                # model/up_wall phases belong to the upscale wrapper; an interpolate engine has
                # no report phase of its own, so its ms_per_frame stays unset (None).
                if wrapper is upscale and "ms_per_frame" not in component:
                    component["ms_per_frame"] = ms_per_frame
                components.append(component)
            if not components:
                return
            record_render_measurements(
                getattr(self, "gpu_profile_path", None),
                components,
                log_fn=log,
            )
        except Exception as error:  # a profile write must never take a render down
            log(f"gpu profile: measurement capture skipped ({error}); render unaffected")

    def _writer_failed(self, reason: str) -> None:
        """Write the one `Failed` record for an encoder-side failure and log the same reason."""
        if getattr(self, "_encoder_failed", False):
            return
        self._encoder_failed = True
        log(f"phase: failed: {reason}")
        self._write_status(getattr(self, "_frames_rendered", 0), phase=PHASE_FAILED)

    def _run_writer(self) -> None:
        """The writer thread's body: run the encoder writer, and mark the render Failed if it fails.

        `FFmpegWrite.write_out_frames` reports its own ffmpeg exit through `onErroredExit`, which leaves
        the process (`os._exit`) - so the slot would never learn about it. The instance's call is wrapped
        here for the duration of the writer: the failure is written to the slot first, then the original
        prints the ffmpeg log and ends the process. An exception that escapes the writer is marked the
        same way and re-raised, so the guard still writes its one `RENDER FAILED` line and leaves.
        """
        buffer = self.writeBuffer
        original = getattr(buffer, "onErroredExit", None)

        def _mark_and_report() -> None:
            process = getattr(buffer, "writeProcess", None)
            code = getattr(process, "returncode", None)
            reason = (f"ffmpeg exited with code {code}" if code
                      else "the encoder failed; the ffmpeg log below says why")
            self._writer_failed(reason)
            if original is not None:
                original()

        if original is not None:
            buffer.onErroredExit = _mark_and_report
        try:
            buffer.write_out_frames()
        except BaseException as error:
            self._writer_failed(f"writer: {type(error).__name__}: {error}")
            raise
        finally:
            if original is not None:
                buffer.onErroredExit = original

    def _await_writer_exit(self) -> str | None:
        """Wait until the writer thread has reaped ffmpeg; return why it failed, or None on success.

        The writer (`FFmpegWrite.write_out_frames`) closes the pipe, waits for the encoder process and
        only then returns, so joining that thread is the point at which the file is really finished. A
        writer that recorded `errorReason` on the buffer wins; otherwise a non-zero `writeProcess.returncode`
        is the reason. Joining from the writer thread itself is a no-op - that call has no wait to do.
        """
        thread = getattr(self, "ffmpegWriteThread", None)
        if thread is not None and thread is not current_thread():
            thread.join()
        buffer = getattr(self, "writeBuffer", None)
        reason = getattr(buffer, "errorReason", None)
        if reason:
            return str(reason)
        process = getattr(buffer, "writeProcess", None)
        code = getattr(process, "returncode", 0)
        if code:
            return f"ffmpeg exited with code {code}"
        return None

    def _close_encoder_and_settle(self, frames_rendered: int) -> str | None:
        """Close the writer's pipe, wait for the encoder, then write Done - or Failed with its reason.

        Until this method returns, ffmpeg is still draining the pipe and finalising the container, so the
        pane must read `Finalising`. The old code wrote `Done` (which the pane shows as Idle) before the
        sentinel that lets the writer close the pipe and wait for the encoder, so the pane could say Idle
        while the file was still being finished. `Done` now follows the writer thread's own exit.
        """
        self._write_status(frames_rendered, phase=PHASE_FINALISING)
        self.writeBuffer.writeQueue.put(None)
        reason = self._await_writer_exit()
        if reason is None:
            self._write_status(frames_rendered, phase=PHASE_DONE)
            return None
        log(f"phase: failed: {reason}")
        self._write_status(frames_rendered, phase=PHASE_FAILED)
        return reason

    def upscalePytorchObject(self, modelPath=None):
        from .pytorch.upscale_torch import UpscalePytorch
        # The metadata-backed fastpath shell holds no weights: only a job whose resolved
        # verdict is fp16 (Best preset, or explicit fp16) can never need the int8 body.
        _fastpath_allowed = (
            resolve_int8_fit(getattr(self, "int8Fit", None),
                             getattr(self, "qualityPreset", "best")) == "fp16"
        )
        return UpscalePytorch(
            modelPath,
            device=self.device,
            precision=self.precision,
            width=self.width,
            height=self.height,
            backend=self.backend,
            tilesize=self.tilesize,
            gpu_id=self.pytorch_gpu_id,
            trt_optimization_level=self.trt_optimization_level,
            trt_tiling_level=self.trt_tiling_level,
            trt_timing_iters=self.trt_timing_iters,
            trt_streams=self.trt_streams,
            pipe_pixel_format=getattr(self, "pipePixelFormat", "yuv420p10le"),
            hdr_mode=self.hdr_mode,
            high_bitdepth=getattr(self, "high_bitdepth", self.hdr_mode),
            tile_reuse=getattr(self, "tileReuse", False),
            tile_lr=getattr(self, "tileReuseSize", 512),
            tile_threshold=getattr(self, "tileReuseThreshold", 0.35),
            trt_static_shape= not self.trt_dynamic_shapes,
            preflight=getattr(self, "preflight", "auto"),
            preflight_frames=(
                int(getattr(self, "totalInputFrames", 0) or 0)
                + int(getattr(self, "preflight_extra_frames", 0) or 0)
            ),
            trt_flavor=getattr(self, "trt_flavor", None),
            profile_path=self._gpu_profile_read_path(),
            allow_fastpath_shell=_fastpath_allowed,
        )
    
    def upscaleNCNNObject(self, scale=None, modelPath=None):
        from .ncnn.upscale_ncnn import UpscaleNCNN
        path, last_folder = os.path.split(modelPath)
        modelPath = os.path.join(path, last_folder, last_folder)
        return UpscaleNCNN(
            modelPath=modelPath,
            num_threads=1,
            scale=self.upscaleTimes if scale is None else scale,
            gpuid=self.ncnn_gpu_id,  # might have this be a setting
            width=self.width,
            height=self.height,
            tilesize=self.tilesize,
        )
    def upscaleONNXObject(self, scale=None, modelPath=None):
        from .onnx.upscale_onnx import UpscaleONNX
        return UpscaleONNX(
            modelPath=modelPath,
            deviceID=self.pytorch_gpu_id,
            precision=self.precision,
            width=self.width,
            height=self.height,
            scale=self.upscaleTimes if scale is None else scale,
            hdr_mode=self.hdr_mode,
        )


    def setupExtraRestoration(self, modelPath):
        log("Setting up Extra Restoration")
        if self.backend == "pytorch" or self.backend == "tensorrt":
            return self.upscalePytorchObject(modelPath)
        
        if self.backend == "ncnn":
            return self.upscaleNCNNObject(scale=1, modelPath=modelPath)

    def setupUpscale(self):
        log("Setting up Upscale")
        # Imported here, not at module scope: the locator table in REPORT.md pins
        # earlier line numbers, and a top-level import would move every one of them.
        from .utils.VramBudget import log_budget, probe as probe_vram, torch_fraction
        # One reading per render, BEFORE any engine takes VRAM. This is the measurement:
        # if free stays high while the desktop freezes, VRAM was not the cause.
        log_budget("vram before engine")
        # Bound OUR allocator's ceiling only, and only for pytorch on CUDA (including
        # --device auto, where probe_vram() proves CUDA really is in use). Do NOT apply
        # this for tensorrt/ncnn: their engine memory lives in the TensorRT heap and the
        # Vulkan allocator, not in torch's caching allocator, so a torch cap would bound
        # nothing there. Any failure is one log line, never a failed render.
        if self.backend == "pytorch" and str(getattr(self, "device", "")).split(":")[0] in ("cuda", "auto"):
            try:
                info = probe_vram()
                if info is not None:
                    torch.cuda.set_per_process_memory_fraction(torch_fraction(info[0]))
            except Exception as error:  # noqa: BLE001 - a budget must not cost the render
                log(f"vram: could not cap the torch allocator ({error})")
        if self.backend == "pytorch" or self.backend == "tensorrt":
            # the tile engine is built for the tile window, so the verdict has to be in
            # before upscalePytorchObject() builds anything
            if self.tileReuse and self.tileReuseMode == "auto":
                verdict = self._probe_tile_reuse(
                    getattr(self, "ffmpegPath", None) or self._probe_ffmpeg_path())
                self.tileReuse = bool(verdict and verdict.use_tiles)

            self.upscaleOption = self.upscalePytorchObject(self.upscaleModel)
            self.modelScale = self.upscaleOption.getScale()
            if hasattr(self.upscaleOption, "yuv10_matrix"):
                self.upscaleOption.yuv10_matrix = getattr(self, "yuv10Matrix", "bt709")
            if hasattr(self.upscaleOption, "yuv8_matrix"):
                self.upscaleOption.yuv8_matrix = getattr(self, "yuv8Matrix", "bt709")

            # The render thread can build the body before this method finishes (observed: "int8: start
            # ... int8Fit=<unset>" logged before the probe's assignment), so a FORCED verdict has to
            # reach the option here, at creation, not after the probe.
            _forced = str(getattr(self, "int8Fit", "auto")).lower()
            _skip_probe = self._int8_probe_skip_reason()
            if not _skip_probe and _forced in ("int8", "fp16"):
                self.upscaleOption.int8Fit = _forced
            if _skip_probe:
                # Nothing in this render will build the int8 body. Probing a non-Compact model used to
                # fail in compact_shape after decoding frames (and closing ffmpeg's rawvideo pipe early
                # printed Broken pipe); a forced fp16 run decoded them for a body that never runs.
                log(f"int8 probe skipped: {_skip_probe}; fp16 engine runs")
                self.int8Frames = None
                self.int8Fit = "fp16"
            else:
                # the int8 body's calibration is taken ONCE, here, before the first frame. It is not a
                # runtime switch: an engine swapped mid-render would mix two error histories inside one gate
                # window. When the body will actually run, ALWAYS run the probe: it is also what decodes the
                # spread frames the body calibrates on. A forced verdict used to skip it, which silently left
                # the body on a single-frame calibration (UpscaleTorch falls back to `frame` when int8Frames
                # is None) - on sample that read 0.566% against the 0.050% the spread calibration gives, i.e.
                # the flag was measuring itself.
                #
                # The verdict is certification, and certification is withdrawn from the evidence chain
                # (2026-11-19): its pair set moved with the configuration, and in this path it never decided
                # anything - a forced int8Fit overwrites it. So a forced caller asks for calibration only and
                # skips the reference forwards; only `auto` still certifies.
                # a diagnostic override: certifying allocates the quantised twin (~2 GB) and that changes the
                # process's memory state, which cudnn's algorithm choice can depend on. RVE_INT8_CERTIFY=1
                # re-runs the certificate in a forced run precisely so that hypothesis can be tested.
                _certify = _forced not in ("int8", "fp16") or \
                    str(os.environ.get("RVE_INT8_CERTIFY", "")).lower() in ("1", "true", "yes")
                _probe_verdict = self._probe_int8_fit(certify=_certify)
                log(f"int8 calibration frames handed to the body: "
                    f"{len(getattr(self, 'int8Frames', None) or [])} "
                    f"(forced verdict: {_forced})")
                if _forced in ("int8", "fp16"):
                    # in calibration-only mode there is no verdict to quote - saying "the probe said int8"
                    # would invent one out of the "admitted by default" return value
                    log(f"int8 fit FORCED to {_forced}; " + (f"the probe said {_probe_verdict}"
                                                              if _certify else "the probe calibrated only"))
                    self.int8Fit = _forced
                else:
                    self.int8Fit = _probe_verdict
            # the verdict has to reach the object that runs frames: gen_render keeps it here, the hook
            # reads it from the upscale option, and until this line existed the body was never built.
            # It must run for a FORCED verdict too, not only for the probe's.
            self.upscaleOption.int8Fit = self.int8Fit
            self.upscaleOption.int8Frames = getattr(self, "int8Frames", None)
            # ---- determinism diagnostics (2026-11-19, rve-render-determinism) ---------------------
            # Removing the probe's certificate moved 0.45% of pixels between two lossless renders, so the
            # render depends on what happened before its first frame. These two arms separate the two
            # candidates: the ~2 GB quantised-twin allocation, and the fp16 engine being warmed as the
            # probe's reference. Env-gated, no effect when unset, and both run at the point the certificate
            # would have run.
            _diag_mb = int(os.environ.get("RVE_DIAG_ALLOC_MB", "0") or 0)
            if _diag_mb:
                _blob = torch.empty(_diag_mb * 1024 * 1024 // 2, device="cuda", dtype=torch.float16)
                del _blob
                log(f"diag: allocated and released {_diag_mb} MB before the first frame (determinism arm)")
            if str(os.environ.get("RVE_DIAG_WARM_ENGINE", "")).lower() in ("1", "true", "yes"):
                try:
                    from .utils.frame import Frame as _F
                    for _ in range(6):
                        _f = _F("tensorrt", int(self.width), int(self.height), "cuda", 0, False,
                                "float16", high_bitdepth=False)
                        _f.set_frame_tensor(torch.rand(1, 3, int(self.height), int(self.width),
                                                      device="cuda", dtype=torch.float16), copy=True)
                        _ = self.upscaleOption(_f).get_frame_tensor()
                        del _f
                    log("diag: warmed the fp16 engine on 6 frames before the first frame "
                        "(determinism arm)")
                except Exception as _error:  # noqa: BLE001 - a diagnostic must not cost a render
                    log("diag: engine warm-up failed (%s)", _error)
            log(f"debug: after assign option={id(self.upscaleOption)} int8Fit={getattr(self.upscaleOption,'int8Fit','<unset>')}",
                level=LEVEL_DEBUG)
            

        if self.backend == "ncnn":
            from .ncnn.upscale_ncnn import getNCNNScale

            self.modelScale = getNCNNScale(modelPath=self.upscaleModel)
            
            self.upscaleOption = self.upscaleNCNNObject(scale=self.modelScale, modelPath=self.upscaleModel)

        if self.backend == "directml":  # i dont want to work with this shit
            from .onnx.upscale_onnx import UpscaleONNX
            self.modelScale = UpscaleONNX.getModelScale(self.upscaleModel)
            
            self.upscaleOption = UpscaleONNX(
                modelPath=self.upscaleModel,
                precision=self.precision,
                width=self.width,
                height=self.height,
                scale=self.modelScale
            )
        self.upscaleTimes = self.modelScale if not self.override_upscale_scale else self.override_upscale_scale
        


    def setupInterpolate(self):
        log("Setting up Interpolation")
        self.sceneDetect = SceneDetect(
            sceneChangeMethod=self.sceneDetectMethod,
            sceneChangeSensitivity=self.sceneDetectSensitivty,
            width=self.width,
            height=self.height,
            model_path=self.sceneDetectModelPath,
            model_backend=self.backend,
            model_dtype=self.precision,
            model_device=self.device,
            model_gpu_id=self.pytorch_gpu_id if self.backend in ["pytorch","tensorrt"] else self.ncnn_gpu_id,
        )
        if self.sceneDetectMethod != "none":
            log("Scene Detection Enabled")

        else:
            log("Scene Detection Disabled")

        if self.backend == "ncnn":
            from .ncnn.interpolate_ncnn import InterpolateRIFENCNN

            self.interpolateOption = InterpolateRIFENCNN(
                interpolateModelPath=self.interpolateModel,
                width=self.width,
                height=self.height,
                gpuid=self.ncnn_gpu_id,
                max_timestep=self.maxTimestep,
                interpolateFactor=self.ceilInterpolateFactor,
                hdr_mode=self.hdr_mode,
            )

        if self.backend == "pytorch" or self.backend == "tensorrt":
            from .pytorch.interpolate_torch import InterpolateFactory

            self.interpolateOption = InterpolateFactory.build_interpolation(
                self.interpolateModel,
                self.backend,
                self.drba,
                modelPath=self.interpolateModel,
                ceilInterpolateFactor=self.ceilInterpolateFactor,
                width=self.width,
                height=self.height,
                device=self.device,
                dtype=self.precision,
                gpu_id=self.pytorch_gpu_id,
                UHDMode=self.UHD_mode,
                trt_optimization_level=self.trt_optimization_level,
                ensemble=self.ensemble,
                dynamicScaledOpticalFlow=self.dynamic_scaled_optical_flow,
                max_timestep=self.maxTimestep,
                hdr_mode=self.hdr_mode,
                trt_static_shape= not self.trt_dynamic_shapes,  # if dynamic shapes are enabled, we have to set the static shape to false (default is true in the model
                preflight=getattr(self, "preflight", "auto"),
                preflight_frames=(
                    int(getattr(self, "totalOutputFrames", 0) or 0)
                    + int(getattr(self, "preflight_extra_frames", 0) or 0)
                ),
                trt_flavor=getattr(self, "trt_flavor", None),
                profile_path=self._gpu_profile_read_path(),
            )


class FrameReuseController:
    """One owner for the temporal-reuse gate, corrector and cached final picture (W3 seam).

    `Render` keeps `temporalReuse`, `temporalCorrection` and `_lastRenderedFrame` as views on this
    object, so status/report publication, W1's dual-statistic calibration, `_reuse_frame` and the
    AST-pinned `seed()` block in `_render_loop` keep their existing contracts while the state has
    one owner. The controller does NOT own GPU upload (`Frame.get_frame_tensor` / `_upload_worker`),
    model calls, or the writer.

    `decide()` runs once per source frame; `emit()` returns the cached final picture with the
    correction applied, named by the source frame; `remember()` caches a fresh final output and
    seeds the corrector from it; `reset()` drops the gate reference, seed pair and cache (for a
    shape change or engine reload).
    """

    def __init__(self, gate=None, corrector=None, *, warp: bool = True, render=None) -> None:
        self.gate = gate
        self.corrector = corrector
        self.warp = bool(warp)
        self._render = render
        self._lastRenderedFrame = None
        self._cached_final = None
        self.last_decision = False
        self.emitted = 0
        self.remembers = 0

    @property
    def cached_final(self):
        """The final pipe-format frame a reuse may emit (the last fresh output)."""
        return self._cached_final

    @property
    def can_emit(self) -> bool:
        return self._cached_final is not None

    def remember_cache(self, final_frame) -> None:
        """Store the final fresh output as both the legacy name and the reuse cache."""
        self._lastRenderedFrame = final_frame
        self._cached_final = final_frame

    def decide(self, source_frame, lr_tensor, *, calibrating: bool = False,
               force_miss: bool = False, dual_gates=None) -> bool:
        """One gate observation per source frame; True only when a cached reuse may be emitted.

        Calibration advances every candidate gate once with ``force_miss=True`` (W1 dual statistic
        selection) and always returns False, so no reuse is emitted during calibration. A reuse
        without a cached final picture is downgraded to a miss and its `gate.reused` increment is
        undone, so `gate.reused` equals the number of pictures actually emitted from cache.
        """
        gate = self.gate
        if gate is None or lr_tensor is None:
            self.last_decision = False
            return False
        if calibrating or force_miss:
            for candidate in (dual_gates.values() if dual_gates else (gate,)):
                candidate.is_duplicate(lr_tensor, force_miss=True)
            self.last_decision = False
            return False
        reuse = bool(gate.is_duplicate(lr_tensor))
        if reuse and not self.can_emit:
            reused = getattr(gate, "reused", 0)
            if reused > 0:
                gate.reused = reused - 1
            reuse = False
        self.last_decision = reuse
        return reuse

    def emit(self, source_frame, lr_tensor):
        """The picture a reuse emits: cached final frame + correction, named by `source_frame`."""
        if not self.can_emit:
            return None
        if self._render is None:
            raise RuntimeError("FrameReuseController.emit needs its owning Render")
        picture = self._render._reuse_picture(source_frame, lr_tensor)
        self.emitted += 1
        return picture

    def remember(self, final_frame, lr_tensor, *, seed_hr=None) -> bool:
        """Cache the final fresh output and seed the corrector pair from it."""
        self.remember_cache(final_frame)
        self.remembers += 1
        if self.corrector is None or lr_tensor is None:
            return True
        if seed_hr is None:
            seed_hr = getattr(final_frame, "_tensor", None)
            if seed_hr is None:
                seed_hr = final_frame.get_frame_tensor()
        self.corrector.payload_matrix = frame_payload_matrix(final_frame)
        return bool(self.corrector.seed(seed_hr, lr_tensor))

    def seed(self, final_frame, lr_tensor, seed_hr=None) -> bool:
        """The `_render_loop` seam: remember the fresh output and seed the corrector pair."""
        return self.remember(final_frame, lr_tensor, seed_hr=seed_hr)

    def reset(self) -> None:
        """Drop gate history, corrector seed pair and cached final picture."""
        gate = self.gate
        if gate is not None and hasattr(gate, "reset"):
            gate.reset()
        self.remember_cache(None)
        if self.corrector is not None and hasattr(self.corrector, "reset"):
            self.corrector.reset()
        self.last_decision = False

