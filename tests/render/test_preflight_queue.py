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
