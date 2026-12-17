"""Queue-aware preflight frames: only pending rows that share the engine add to the auto estimate."""
from __future__ import annotations

from types import SimpleNamespace

from src.ui.render.preflight_queue import shared_engine_pending_frames


def _job(frames: int, status: str = "pending", *, model: str = "model.pth", w: int = 854, h: int = 480,
         backend: str = "tensorrt", tiling: bool = False, tilesize: str = "256"):
    job = SimpleNamespace(
        upscaleModelFile=model,
        upscaleModelArch="custom",
        denoiseModelFile=None,
        deblurModelFile=None,
        decompressModelFile=None,
        videoWidth=w,
        videoHeight=h,
        videoFrameCount=frames,
        backend=backend,
        tilingEnabled=tiling,
        tilesize=tilesize,
        overrideUpscaleScale=None,
    )
    job.state = SimpleNamespace(status=status)
    return job


def test_same_model_resolution_rows_add_all_non_terminal_frames():
    current = _job(240, "rendering")
    rows = [current, _job(300, "done"), _job(100), _job(500, "failed"), _job(700, "cancelled"), _job(50)]
    assert shared_engine_pending_frames(current, rows) == 450


def test_the_batch_total_stays_the_same_as_rows_finish():
    first = _job(240, "rendering")
    second = _job(300, "pending")
    first_total = 240 + shared_engine_pending_frames(first, [first, second])
    assert first_total == 540

    finished_first = _job(240, "done")
    current_second = _job(300, "rendering")
    second_total = 300 + shared_engine_pending_frames(current_second, [finished_first, current_second])
    assert second_total == first_total


def test_other_resolution_or_model_or_tiling_does_not_count():
    current = _job(240, "rendering")
    rows = [
        current,
        _job(300, w=1280, h=720),
        _job(400, model="other.pth"),
        _job(500, tiling=True),
        _job(600, backend="ncnn"),
        _job(700),
    ]
    assert shared_engine_pending_frames(current, rows) == 700


def test_row_without_any_engine_is_zero():
    current = _job(240, "rendering", model=None)
    rows = [current, _job(300, model=None)]
    assert shared_engine_pending_frames(current, rows) == 0


def test_current_row_is_never_counted_twice():
    current = _job(240, "pending")
    assert shared_engine_pending_frames(current, [current, _job(120)]) == 120


def _engine_job(frames: int, status: str = "pending", **options):
    job = _job(frames, status)
    for name, value in options.items():
        setattr(job, name, value)
    return job


def test_different_engine_affecting_options_do_not_share_a_batch():
    current = _engine_job(240, interpolateModelFile="rife46.pth", precision="float16",
                          dynamic_tensorrt_engine="False", trt_optimization_level="5",
                          trt_tiling_level="full", trt_workspace_size=0, ensemble=False)
    rows = [
        current,
        _engine_job(300, interpolateModelFile="rife47.pth", precision="float16",
                    dynamic_tensorrt_engine="False", trt_optimization_level="5",
                    trt_tiling_level="full", trt_workspace_size=0, ensemble=False),
        _engine_job(400, interpolateModelFile="rife46.pth", precision="float32",
                    dynamic_tensorrt_engine="False", trt_optimization_level="5",
                    trt_tiling_level="full", trt_workspace_size=0, ensemble=False),
        _engine_job(500, interpolateModelFile="rife46.pth", precision="float16",
                    dynamic_tensorrt_engine="True", trt_optimization_level="5",
                    trt_tiling_level="full", trt_workspace_size=0, ensemble=False),
        _engine_job(600, interpolateModelFile="rife46.pth", precision="float16",
                    dynamic_tensorrt_engine="False", trt_optimization_level="3",
                    trt_tiling_level="full", trt_workspace_size=0, ensemble=False),
        _engine_job(700, interpolateModelFile="rife46.pth", precision="float16",
                    dynamic_tensorrt_engine="False", trt_optimization_level="5",
                    trt_tiling_level="moderate", trt_workspace_size=0, ensemble=False),
        _engine_job(800, interpolateModelFile="rife46.pth", precision="float16",
                    dynamic_tensorrt_engine="False", trt_optimization_level="5",
                    trt_tiling_level="full", trt_workspace_size=1024, ensemble=False),
        _engine_job(900, interpolateModelFile="rife46.pth", precision="float16",
                    dynamic_tensorrt_engine="False", trt_optimization_level="5",
                    trt_tiling_level="full", trt_workspace_size=0, ensemble=True),
    ]
    assert shared_engine_pending_frames(current, rows) == 0


def test_matching_new_engine_options_and_interpolation_only_rows_share():
    current = _engine_job(240, interpolateModelFile="rife46.pth", precision="float16",
                          dynamic_tensorrt_engine="False", trt_optimization_level="5",
                          trt_tiling_level="full", trt_workspace_size=0, ensemble=False)
    same = _engine_job(360, interpolateModelFile="rife46.pth", precision="float16",
                       dynamic_tensorrt_engine="False", trt_optimization_level="5",
                       trt_tiling_level="full", trt_workspace_size=0, ensemble=False)
    assert shared_engine_pending_frames(current, [current, same]) == 360

    interpolate_only = _engine_job(120, model=None, interpolateModelFile="rife46.pth")
    assert shared_engine_pending_frames(interpolate_only, [interpolate_only, _job(60, model=None)]) == 0
    assert shared_engine_pending_frames(
        interpolate_only,
        [interpolate_only, _engine_job(60, model=None, interpolateModelFile="rife46.pth")],
    ) == 60


def test_flavor_difference_does_not_share_a_batch(monkeypatch):
    monkeypatch.delenv("RVE_TRT_FLAVOR", raising=False)
    standard = _engine_job(240, trt_flavor="standard")
    rtx = _engine_job(300, trt_flavor="rtx")
    assert shared_engine_pending_frames(standard, [standard, rtx]) == 0
    assert shared_engine_pending_frames(standard, [standard, rtx, _engine_job(60, trt_flavor="standard")]) == 60


def test_env_flavor_and_preflight_mode_are_part_of_the_identity(monkeypatch):
    monkeypatch.setenv("RVE_TRT_FLAVOR", "rtx")
    default = _engine_job(240, preflight="auto")
    explicit_standard = _engine_job(300, trt_flavor="standard")
    assert shared_engine_pending_frames(default, [default, explicit_standard]) == 0
    assert shared_engine_pending_frames(
        explicit_standard, [explicit_standard, _engine_job(60, trt_flavor="standard")],
    ) == 60

    monkeypatch.delenv("RVE_TRT_FLAVOR", raising=False)
    auto = _engine_job(240, preflight="auto")
    fast = _engine_job(300, preflight="fast")
    assert shared_engine_pending_frames(auto, [auto, fast]) == 0
