"""One display publication carries the result AND the original it came from [p4-pair].

The render loop holds both pictures at the same moment: `frame` is the composite it just produced and
`source_frame` is the input frame that produced it. Until this wave they reached the pane through two
separate segments, published one after the other, so nothing tied one half to the other half's moment -
the pane had to hold two blocks and hope they agreed.

The protocol now says one slot holds ``result || original`` (each ``w * h * 3`` RGB888, the result FIRST so
a reader that predates the flag still copies the picture), the header's ``flags`` bit 1 says the original is
there, and the header's new word names the source frame (`original_index`).

This wave changes the protocol only - the pane keeps painting the result exactly as before and nothing
consumes the pair yet (phase 4b does). What is pinned here:

* the renderer submits a PAIR (one stager call, one event) when it has a source frame, and publishes the
  previous pair split back into result + original (the stager hands one payload, the channel wants two);
* the header says what the slot holds: flag on plus the index for a pair, flag off and no index for a
  single picture;
* the forced seek frame stays SINGLE - it has no pair to belong to;
* a block too small for a pair still shows its result: a courtesy must never cost the picture.

This interpreter has no torch/cv2: the module is imported with bare stubs (the trick
`backend/tests/test_fps_series.py` uses) and the stubs are removed again at import time so
later tests still skip rather than importing a fake.
"""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import pytest

_STUBBED = []
for _name in ("torch", "cv2"):
    try:
        __import__(_name)
    except ImportError:
        sys.modules[_name] = types.ModuleType(_name)
        _STUBBED.append(_name)

_RENDER_VIDEO = pytest.importorskip("backend.rve_backend.render_video")

if _STUBBED:
    for _name in _STUBBED:
        sys.modules.pop(_name, None)
    sys.modules.pop("backend.rve_backend.render_video", None)


from backend.rve_backend.utils import DisplayChannel as DC  # noqa: E402
from backend.rve_backend.utils.shm import create as shm_create  # noqa: E402

Render = _RENDER_VIDEO.Render

WIDTH = HEIGHT = 2
PICTURE = WIDTH * HEIGHT * 3
RESULT = bytes((0x10 + i) & 0xFF for i in range(PICTURE))
ORIGINAL = bytes((0x80 + i) & 0xFF for i in range(PICTURE))
FRAME = object()                 # the stager, not this test, knows how to read a frame's tensor
SOURCE = object()
ORIGINAL_INDEX = 7

_counter = 0


def _name(slug: str) -> str:
    global _counter
    _counter += 1
    return f"/rve-pair-test-{slug}-{__import__('os').getpid()}-{_counter}"


class FakeChannel:
    """Records publishes; `wanted()` is controllable; no shared memory."""

    attached = True

    def __init__(self, wanted: bool = True) -> None:
        self._wanted = wanted
        self.publishes: list[dict] = []

    def wanted(self) -> bool:
        return self._wanted

    def publish(self, payload, width, height, fmt=1, time_s=None, seek_generation=None,
                original=None, original_index=None):
        self.publishes.append({"payload": payload, "width": width, "height": height, "fmt": fmt,
                               "time_s": time_s, "seek_generation": seek_generation,
                               "original": original, "original_index": original_index})
        return True


class FakeStager:
    """Answers `take` from a script, records `submit`/`submit_pair`; no device, no page-locked buffer."""

    def __init__(self, takes=None, busy: bool = False) -> None:
        self._takes = list(takes or [])
        self._busy = bool(busy)
        self.submits: list[tuple] = []
        self.pairs: list[tuple] = []

    def take(self, force: bool = False):
        return self._takes.pop(0) if self._takes else None

    def busy(self) -> bool:
        return self._busy

    def submit(self, frame, width=None, height=None, fmt=1, time_s=None):
        self.submits.append((frame, time_s))
        return True

    def submit_pair(self, result, source, time_s=None, original_index=None):
        self.pairs.append((result, source, time_s, original_index))
        return True


def _render(channel, stager):
    render = object.__new__(Render)
    render.displayChannel = channel
    render.displayStager = stager
    render.displayEvery = 1
    render._displayCounter = 0
    render._displayHoldUntil = 0.0
    return render


# --- the renderer's side: one submit, then one split publication -------------------------------------


def test_a_pair_is_published_as_the_result_and_its_original_side_by_side():
    """The stager hands ONE payload (`result || original`); the channel is told which half is which.

    The split happens here, not in the channel, because only the caller knows `w`/`h`: the slot is one
    buffer by contract, so a pair of pictures is still two arguments at the publish boundary.
    """
    channel, stager = FakeChannel(), FakeStager([(RESULT + ORIGINAL, 1, WIDTH, HEIGHT, 1.25, True, ORIGINAL_INDEX)])
    render = _render(channel, stager)

    assert render._publish_display(FRAME, time_s=1.5, source_frame=SOURCE,
                                   original_index=ORIGINAL_INDEX) is True

    publish = channel.publishes[0]
    assert publish["payload"] == RESULT, "the RESULT is the first half - an old reader copies exactly this"
    assert publish["original"] == ORIGINAL, "the ORIGINAL is the second half"
    assert publish["original_index"] == ORIGINAL_INDEX
    assert (publish["width"], publish["height"]) == (WIDTH, HEIGHT)
    assert publish["time_s"] == pytest.approx(1.25), "the staged picture keeps its own time, not this frame's"
    assert stager.pairs == [(FRAME, SOURCE, 1.5, ORIGINAL_INDEX)], "both halves staged in one call"
    assert stager.submits == [], "a pair is not two single submissions"


def test_a_publication_without_an_original_publishes_the_result_alone():
    """Flag off: the writer has no source frame this iteration and the pane reads it as it always did."""
    channel, stager = FakeChannel(), FakeStager([(RESULT, 1, WIDTH, HEIGHT, 1.25, False, None)])
    render = _render(channel, stager)

    assert render._publish_display(FRAME, time_s=1.5) is True

    publish = channel.publishes[0]
    assert publish["payload"] == RESULT
    assert publish["original"] is None and publish["original_index"] is None
    assert stager.pairs == []
    assert stager.submits == [(FRAME, 1.5)], "no source frame: one single-picture submission as before"


def test_the_forced_seek_frame_stays_single_even_when_a_source_is_handed_over():
    """A seek frame was decoded outside the render's stream: there is no source frame of the same moment.

    The forced path stages synchronously (the pane is waiting on exactly this picture), so it must publish
    the result and nothing else - a pair here would claim a partner that does not exist.
    """
    channel = FakeChannel()
    stager = FakeStager([None, (RESULT, 1, WIDTH, HEIGHT, 1.888, False, None)])
    render = _render(channel, stager)

    assert render._publish_display(FRAME, force=True, time_s=1.888, seek_generation=3,
                                   source_frame=SOURCE, original_index=ORIGINAL_INDEX) is True
    assert stager.submits == [(FRAME, 1.888)], "the seek path stages one picture and waits for it"
    assert stager.pairs == [], "a forced frame has no pair"
    publish = channel.publishes[0]
    assert publish["original"] is None and publish["original_index"] is None
    assert publish["seek_generation"] == 3, "the seek identity is unchanged by this wave"


# --- the header --------------------------------------------------------------------------------------


# --- the published index names the BASE picture's .srcpts line, interpolation included -------------


class _Frame:
    """A picture the render loop can queue and stage; the index pairing is the only subject here."""

    def __init__(self, payload: bytes, pts: float) -> None:
        self._payload = payload
        self.pts = pts
        self.width = WIDTH
        self.height = HEIGHT

    def get_frame_bytes(self) -> bytes:
        return self._payload


class _WriteQueue:
    def __init__(self) -> None:
        self.items: list[bytes] = []

    def put(self, item) -> None:
        self.items.append(item)


class _PairingStager:
    """Mimics DisplayStager's pair ownership without a device: the previous pair is what `take` answers."""

    def __init__(self) -> None:
        self._pending = None
        self.pairs: list[tuple] = []

    def busy(self) -> bool:
        return False

    def take(self, force: bool = False):
        pending, self._pending = self._pending, None
        return pending

    def submit(self, *args, **kwargs):  # pragma: no cover - a paired render must never take this path
        raise AssertionError("with a source frame the loop must stage a pair")

    def submit_pair(self, result, source, time_s=None, original_index=None):
        self.pairs.append((result, source, time_s, original_index))
        payload = result.get_frame_bytes() + source.get_frame_bytes()
        self._pending = (payload, 1, WIDTH, HEIGHT, time_s, True, original_index)
        return True


class _Info:
    def get_is_paused(self) -> bool:
        return False

    def setFramesRendered(self, _n) -> None:
        pass

    def stopWriting(self) -> None:
        pass


class _Phases:
    def first(self, _name: str) -> bool:
        return False


def _run_block(base_payloads, interp_payloads=None, factor=1):
    """Drive the real render loop over these pictures; returns the queued order and published pairs."""
    channel, stager = FakeChannel(), _PairingStager()
    queue = _WriteQueue()
    render = _render(channel, stager)
    render._displayHoldUntil = 0.0
    render.displayBox = None
    render.writeBuffer = types.SimpleNamespace(writeQueue=queue, outputFile="")
    render.srcptsPath = None
    render._out_src_pts = []
    render._names_handle = None
    render.informationHandler = _Info()
    render._phases = _Phases()
    render._progress = _Phases()
    render.extraRestorationModels = []
    render.statusChannel = None
    render.interpolateFactor = factor
    render.ceilInterpolateFactor = factor
    render.upscaleModel = None
    render.upscaleOption = None
    render.override_upscale_scale = False
    render.stamped_frames = True
    render.fps = 10.0
    render.totalOutputFrames = len(base_payloads) * factor
    render._last_source_pts = None
    render._last_payload = None
    render._source_has_gaps = True
    render.temporalReuse = None
    frames = [_Frame(payload, i / 10.0) for i, payload in enumerate(base_payloads)]

    def take_frame():
        return frames.pop(0) if frames else None

    render._take_frame = take_frame
    if interp_payloads is not None:
        remaining = list(interp_payloads)
        render.interpolateModel = "fake-interpolator"
        render.sceneDetect = types.SimpleNamespace(detect=lambda _frame: False)
        render.interpolateOption = lambda img1=None, transition=False: [
            remaining.pop(0) for _ in range(factor - 1)
        ]
    else:
        render.interpolateModel = None
        render.sceneDetect = None
        render.interpolateOption = None
    total = render._render_loop()
    return render, channel, stager, queue, total


@pytest.mark.parametrize("factor", [2, 3])
def test_the_published_index_names_the_base_pictures_srcpts_line_when_interpolating(factor):
    """With F > 1 the pair's original_index must equal the base picture's .srcpts line, not the first interpolated one.

    The renderer queues the F-1 interpolated pictures BEFORE the base picture, and the sidecar appends one line per
    queued picture; the base picture's line is therefore `frames_rendered + (F-1)`. The pair was published with
    `frames_rendered`, naming the first interpolated line instead.
    """
    base_payloads = [bytes([0x10 + i]) * PICTURE for i in range(3)]
    interp_payloads = [bytes([0x80 + n]) * PICTURE for n in range(3 * (factor - 1))]
    render, channel, _stager, queue, total = _run_block(base_payloads, interp_payloads, factor)

    assert total == 3 * factor
    assert len(queue.items) == 3 * factor, "F-1 interpolated pictures plus the base picture per source frame"
    assert len(channel.publishes) == 2, "the first two pairs are published one frame later; the third is staged"
    for i, publish in enumerate(channel.publishes):
        base_line = queue.items.index(base_payloads[i])
        first_interp_line = i * factor
        assert base_line == first_interp_line + factor - 1
        assert publish["payload"] == base_payloads[i], "the publication carries this base picture"
        assert publish["original"] == base_payloads[i]
        assert publish["original_index"] == base_line, (
            f"F={factor}: published original_index {publish['original_index']} must name the base picture's "
            f".srcpts line {base_line}, not the first interpolated line {first_interp_line}"
        )
        assert publish["original_index"] != first_interp_line
        assert render._out_src_pts[base_line] == pytest.approx(i / 10.0)


def test_the_single_rate_render_keeps_the_base_picture_line_unchanged():
    """F == 1 has no interpolated lines before the base picture: the published index is the base line, as before."""
    base_payloads = [bytes([0x10 + i]) * PICTURE for i in range(3)]
    _render_obj, channel, _stager, queue, total = _run_block(base_payloads)

    assert total == 3
    assert len(queue.items) == 3
    assert len(channel.publishes) == 2
    for i, publish in enumerate(channel.publishes):
        base_line = queue.items.index(base_payloads[i])
        assert base_line == i
        assert publish["payload"] == base_payloads[i]
        assert publish["original_index"] == base_line == i


def _channel(box=(WIDTH, HEIGHT), name: str | None = None) -> DC.DisplayChannel:
    channel = DC.DisplayChannel(name or _name("ch"), box=box)
    assert channel.attached
    channel._shm.buf[DC.OFFSET_WANTED] = 1        # what the pane does when it starts watching
    return channel


def test_a_pair_publication_sets_the_flag_and_writes_the_index_after_the_time():
    channel = _channel()
    try:
        assert channel.publish(RESULT, WIDTH, HEIGHT, original=ORIGINAL,
                               original_index=ORIGINAL_INDEX) is True
        seq, width, height, fmt, _wanted, flags, reserved, stamp, index = DC.HEADER.unpack_from(
            channel._shm.buf, 0)
        assert (width, height, fmt) == (WIDTH, HEIGHT, DC.FMT_RGB888)
        assert flags == DC.DISPLAY_FLAG_HAS_ORIGINAL, "bit 1, and bit 0 (the seek answer) stays clear"
        assert (reserved, index) == (0, ORIGINAL_INDEX)
        assert channel.published_original_index() == ORIGINAL_INDEX
        start = DC.HEADER_SIZE + ((int(seq) - 1) & 1) * channel.slot_size
        assert bytes(channel._shm.buf[start:start + PICTURE]) == RESULT
        assert bytes(channel._shm.buf[start + PICTURE:start + 2 * PICTURE]) == ORIGINAL
        assert stamp == DC.TIME_UNSET
    finally:
        channel.close()


def test_a_single_publication_keeps_the_flag_off_and_names_no_original():
    channel = _channel()
    try:
        assert channel.publish(RESULT, WIDTH, HEIGHT, seek_generation=4) is True
        flags, reserved, index = DC.HEADER.unpack_from(channel._shm.buf, 0)[5], \
            DC.HEADER.unpack_from(channel._shm.buf, 0)[6], DC.HEADER.unpack_from(channel._shm.buf, 0)[8]
        assert flags == DC.DISPLAY_FLAG_SEEK_ANSWER, "a seek answer, and no original"
        assert (reserved, index) == (4, 0), "the pair word stays zero when there is no original"
        assert channel.published_original_index() is None
    finally:
        channel.close()


def test_a_block_too_small_for_a_pair_still_shows_its_result():
    """An older pane's block holds one picture per slot; the pair degrades instead of losing the picture.

    The result comes first, so "this slot cannot also hold the original" costs the original and nothing else.
    """
    name = _name("old-block")
    segment = shm_create(name, DC.HEADER_SIZE + 2 * PICTURE)      # the layout before the pair
    channel = None
    try:
        channel = DC.DisplayChannel(name, box=(WIDTH, HEIGHT))
        assert channel.attached and not channel.created
        assert channel.slot_size == PICTURE
        channel._shm.buf[DC.OFFSET_WANTED] = 1
        assert channel.publish(RESULT, WIDTH, HEIGHT, original=ORIGINAL,
                               original_index=ORIGINAL_INDEX) is True
        seq, *_rest = DC.HEADER.unpack_from(segment.buf, 0)
        flags, index = DC.HEADER.unpack_from(segment.buf, 0)[5], DC.HEADER.unpack_from(segment.buf, 0)[8]
        assert flags == 0 and index == 0, "no room for the original: say so, do not claim it"
        assert channel.published_original_index() is None
        start = DC.HEADER_SIZE + ((int(seq) - 1) & 1) * channel.slot_size
        assert bytes(segment.buf[start:start + PICTURE]) == RESULT
    finally:
        if channel is not None:
            channel.close()
        segment.close()
        segment.unlink()


def test_display_stager_imports_and_answers_empty_cases_without_torch():
    """The stager reads torch lazily, so importing it must not require torch even on a torch-enabled host."""
    repo_root = Path(__file__).resolve().parents[2]
    script = (
        "import sys\n"
        f"sys.path.insert(0, {str(repo_root)!r})\n"
        "sys.modules['torch'] = None\n"
        "sys.modules['torch.nn'] = None\n"
        "sys.modules['cv2'] = None\n"
        "from backend.rve_backend.utils.DisplayStager import DisplayStager\n"
        "stager = DisplayStager(4, 4)\n"
        "assert stager.busy() is False and stager.take() is None\n"
        "assert stager.submit(None) is False\n"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_a_non_pooled_held_payload_is_kept_by_reference_without_a_copy():
    """The CFR pad holds a frame's payload by reference when pooling is off; only a pooled slot copies."""
    render = object.__new__(Render)
    render.pooled_output = False
    payload = bytearray(b"frame-bytes")
    frame = types.SimpleNamespace(get_frame_bytes=lambda: b"another-array")
    assert render._keep_held_payload(frame, payload) is payload

    render.pooled_output = True
    pooled = bytearray(b"pooled-slot")
    held = render._keep_held_payload(types.SimpleNamespace(get_frame_bytes=lambda: pooled), payload)
    assert held == b"pooled-slot" and held is not pooled, "a pooled slot must be copied before reuse"
