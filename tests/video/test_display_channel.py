"""The display channel's byte contract, offscreen and without a GPU.

The pane reads these bytes with its own copy of the layout (`src/ui/dialogs/QTcustom.py`), so every offset here
is a promise between two processes that never see each other's code: a field at the wrong offset does
not raise, it draws a torn or colour-shifted picture. These tests pin the offsets, the two-slot sequence
flip, the "nobody is watching" refusal and a real shared-memory round trip, plus the 16-byte seek block
whose newest generation the render loop acts on.

No torch, no CUDA, no ffmpeg: the channel and the request block are plain memory, and the stager is only
asked the questions that must answer without a device.
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

_ROOT = str(Path(__file__).resolve().parents[2])
for _path in (_ROOT, os.path.join(_ROOT, "backend")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from src.utils import DisplayChannel as DC  # noqa: E402
from src.utils.DisplayStager import DisplayStager, fit_box  # noqa: E402
from src.utils.shm import attach as shm_attach  # noqa: E402

# Both the app and the backend own a namespace submodule `src.constants`. Importing the backend modules above
# caches the BACKEND's copy; a later app import in the same process then lacks `has_network` and fails collection
# (measured on the base commit with the three-module acceptance list). Drop the cache as `test_display_wiring.py`
# does; conftest rebinds the app's copy at collection_finish.
sys.modules.pop("src.constants", None)

_counter = 0


def _name(slug: str) -> str:
    """A fresh segment name: the pid keeps parallel runs out of each other's blocks."""
    global _counter
    _counter += 1
    return f"/rve-display-test-{slug}-{os.getpid()}-{_counter}"


def _channel(box=(4, 4), slug="ch") -> DC.DisplayChannel:
    channel = DC.DisplayChannel(_name(slug), box=box)
    assert channel.attached, "a channel with a name creates its block when the GUI has not"
    assert channel.created
    return channel


def _ask(channel: DC.DisplayChannel) -> None:
    """What the pane does when it starts watching."""
    channel._shm.buf[DC.OFFSET_WANTED] = 1


def _frame(seed: int, width: int = 2, height: int = 2) -> bytes:
    return bytes(((seed + i) & 0xFF) for i in range(width * height * 3))


# --- header ----------------------------------------------------------------------------------------


def test_the_header_is_the_literal_struct_and_wanted_sits_at_offset_nine():
    # Whitespace in a struct format is decoration; the layout is now generated from the field table, so the
    # pin compares the canonical spelling and every offset/size below still pins the wire itself.
    assert DC.HEADER.format.replace(" ", "") == "<IHHBBBIdI"
    # the literal struct: 4 + 2 + 2 + 1 + 1 + 1 + 4 + 8 + 4 - the `I` is the reserved word, the `d` the picture's
    # time, the trailing `I` the original's source frame
    assert DC.HEADER.size == DC.HEADER_SIZE == 27
    assert (DC.OFFSET_SEQ, DC.OFFSET_WIDTH, DC.OFFSET_HEIGHT, DC.OFFSET_FMT,
            DC.OFFSET_WANTED, DC.OFFSET_FLAGS, DC.OFFSET_RESERVED) == (0, 4, 6, 8, 9, 10, 11)
    assert DC.OFFSET_TIME == 15
    assert DC.OFFSET_ORIGINAL_INDEX == 23
    packed = DC.HEADER.pack(7, 640, 360, DC.FMT_RGB888, 3, 0, 0, 3.5, 9)
    assert len(packed) == 27
    # the pane's poll is a single byte at 9; every field BEFORE it must stay where it is
    assert packed[DC.OFFSET_WANTED] == 3
    assert DC.HEADER.unpack(packed) == (7, 640, 360, 1, 3, 0, 0, 3.5, 9)
    # the slots start where the struct ends, never at a hard-coded offset
    assert DC.HEADER_SIZE == DC.OFFSET_TIME + 8 + 4


# --- the writer's side -----------------------------------------------------------------------------


def test_publish_refuses_when_the_pane_is_not_asking():
    channel = _channel()
    try:
        assert channel.wanted() is False
        assert channel.publish(_frame(0), 2, 2) is False
        assert channel.seq == 0, "a refused publish must not advance the sequence"
    finally:
        channel.close()


def test_two_slots_and_the_sequence_flips():
    channel = _channel(box=(2, 2))
    try:
        _ask(channel)
        first = _frame(0)
        second = _frame(100)
        assert channel.publish(first, 2, 2) is True
        assert channel.seq == 1
        slot_of_first = DC.HEADER_SIZE
        assert bytes(channel._shm.buf[slot_of_first:slot_of_first + 12]) == first
        assert channel.publish(second, 2, 2) is True
        assert channel.seq == 2
        # a second slot, after the first one, and the first one is left as it was
        slot_of_second = DC.HEADER_SIZE + channel.slot_size
        assert bytes(channel._shm.buf[slot_of_second:slot_of_second + 12]) == second
        assert bytes(channel._shm.buf[slot_of_first:slot_of_first + 12]) == first
        # the newest complete slot is (seq - 1) & 1, and it holds the frame just published
        assert (channel.seq - 1) & 1 == 1
    finally:
        channel.close()


def test_a_payload_larger_than_the_slot_is_refused_not_truncated():
    channel = _channel(box=(2, 2))
    try:
        _ask(channel)
        assert channel.slot_size == 2 * 12, "a slot holds the result AND its original"
        assert channel.publish(_frame(0, 4, 4), 4, 4) is False
        assert channel.seq == 0
    finally:
        channel.close()


def test_a_payload_whose_length_disagrees_with_its_geometry_is_refused():
    channel = _channel(box=(2, 2))
    try:
        _ask(channel)
        assert channel.publish(b"\x00" * 11, 2, 2) is False
        assert channel.seq == 0
    finally:
        channel.close()


def test_a_publish_can_name_the_picture_it_sends():
    """The seek path knows the media time of the frame it decoded; that is what makes the landing checkable.

    A sequence number proves a NEW publication, not WHICH picture (2026-11-24).
    """
    channel = _channel(box=(2, 2))
    try:
        _ask(channel)
        assert channel.publish(_frame(0, 2, 2), 2, 2, time_s=3.5) is True
        assert channel.published_time() == 3.5
        assert channel.publish(_frame(1, 2, 2), 2, 2) is True
        assert channel.published_time() is None, "a picture the writer cannot name must not report a time"
    finally:
        channel.close()


def test_a_publish_can_name_the_seek_request_it_answers():
    """The one publish that answers a seek carries the generation, so the pane can close on identity, not on a name.

    A media time cannot be that identity: the streaming path names every frame it draws, so "the first picture with a
    time" is the playhead, not the request (measured live 2026-11-24: a press at 1.888 s was closed by 4.046 s).
    """
    channel = _channel(box=(2, 2))
    try:
        _ask(channel)
        assert channel.publish(_frame(0, 2, 2), 2, 2, time_s=4.046) is True
        assert channel.published_seek_generation() == 0, "a streaming frame answers no request"
        assert channel.publish(_frame(1, 2, 2), 2, 2, time_s=1.888, seek_generation=7) is True
        assert channel.published_seek_generation() == 7
        assert channel.published_time() == pytest.approx(1.888)
        flags, reserved = DC.HEADER.unpack_from(channel._shm.buf, 0)[5:7]
        assert (flags, reserved) == (DC.DISPLAY_FLAG_SEEK_ANSWER, 7)
        assert channel.publish(_frame(2, 2, 2), 2, 2, time_s=4.1) is True
        assert channel.published_seek_generation() == 0, "the flag and the word go back to zero with the next stream frame"
        assert DC.HEADER.unpack_from(channel._shm.buf, 0)[5:7] == (0, 0)
    finally:
        channel.close()


# --- the reader's side, through a real segment -----------------------------------------------------


def test_a_full_publish_read_round_trip_through_shared_memory():
    name = _name("roundtrip")
    channel = DC.DisplayChannel(name, box=(4, 4))
    assert channel.attached and channel.created
    reader = None
    try:
        _ask(channel)
        payload = _frame(7, 3, 2)          # 3x2 is inside a 4x4 box, i.e. an aspect-preserving fit
        assert channel.publish(payload, 3, 2) is True

        reader = shm_attach(name)
        seq, width, height, fmt, wanted, flags, reserved, stamp, index = DC.HEADER.unpack_from(reader.buf, 0)
        assert (width, height, fmt) == (3, 2, DC.FMT_RGB888)
        assert wanted == 1, "the writer must leave the pane's own byte alone"
        assert (flags, reserved, index) == (0, 0, 0), "a single picture claims no original"
        assert stamp == DC.TIME_UNSET, "a publish without a time must say so, not claim second zero"
        slot = (seq - 1) & 1
        start = DC.HEADER_SIZE + slot * ((len(reader.buf) - DC.HEADER_SIZE) // 2)
        assert bytes(reader.buf[start:start + 18]) == payload
    finally:
        if reader is not None:
            reader.close()
        channel.close()


# --- the pair: one publication carries the result and its original [p4-pair] -------------------------


def test_a_pair_publication_carries_the_result_then_the_original_in_one_slot():
    """One slot holds ``result || original``: the result FIRST, so a reader that predates the flag still copies it."""
    channel = _channel(box=(2, 2))
    try:
        _ask(channel)
        result, original = _frame(0), _frame(100)
        assert channel.publish(result, 2, 2, original=original, original_index=11) is True
        seq, width, height, fmt, wanted, flags, reserved, stamp, index = DC.HEADER.unpack_from(channel._shm.buf, 0)
        assert (width, height, fmt) == (2, 2, DC.FMT_RGB888)
        assert flags == DC.DISPLAY_FLAG_HAS_ORIGINAL, "bit 1 says the slot holds a pair; bit 0 stays clear"
        assert (reserved, index) == (0, 11)
        assert stamp == DC.TIME_UNSET
        assert channel.published_original_index() == 11
        start = DC.HEADER_SIZE + ((int(seq) - 1) & 1) * channel.slot_size
        assert bytes(channel._shm.buf[start:start + 12]) == result
        assert bytes(channel._shm.buf[start + 12:start + 24]) == original
    finally:
        channel.close()


def test_a_single_publication_keeps_the_original_flag_off_and_the_index_zero():
    channel = _channel(box=(2, 2))
    try:
        _ask(channel)
        assert channel.publish(_frame(0), 2, 2) is True
        fields = DC.HEADER.unpack_from(channel._shm.buf, 0)
        assert fields[5] == 0, "no original: neither bit is set"
        assert fields[8] == 0, "the pair word stays zero, so an old header reader sees what it always saw"
        assert channel.published_original_index() is None
    finally:
        channel.close()


def test_an_old_reader_still_gets_the_result_out_of_a_pair_payload():
    """The compatibility the layout is built on: a reader that never looks at the flag copies ``w * h * 3`` from the
    start of the slot and draws exactly the picture it drew before the pair existed."""
    channel = _channel(box=(2, 2))
    try:
        _ask(channel)
        result, original = _frame(3), _frame(200)
        assert channel.publish(result, 2, 2, original=original, original_index=4) is True
        seq = channel.seq
        start = DC.HEADER_SIZE + ((int(seq) - 1) & 1) * channel.slot_size
        first_half = bytes(channel._shm.buf[start:start + 2 * 2 * 3])
        assert first_half == result, "the first picture is the result, byte for byte"
        # and the header's first eight fields are where they always were: an old reader's offsets still land.
        old_fields = DC.HEADER.unpack_from(channel._shm.buf, 0)[:8]
        assert old_fields[1:4] == (2, 2, DC.FMT_RGB888)
        assert channel.slot_size == 2 * 2 * 2 * 3, "the slot holds a pair, so an old reader's picture fits twice"
    finally:
        channel.close()


def test_a_pair_round_trip_through_a_real_block_hands_over_both_images_and_the_index():
    pytest.importorskip("PySide6")
    from src.preview.transport.channel import DisplayReader  # the app's reader, not the backend's channel

    name = _name("pair-roundtrip")
    channel = DC.DisplayChannel(name, box=(2, 2))
    reader = None
    try:
        assert channel.attached and channel.created
        reader = DisplayReader(name, box=(2, 2))
        reader.set_wanted(True)
        result, original = _frame(5), _frame(180)
        assert channel.publish(result, 2, 2, time_s=1.25, original=original, original_index=13) is True

        image = reader.poll()
        assert image is not None
        assert image.pixelColor(0, 0).getRgb()[:3] == tuple(result[:3]), "poll still hands over the RESULT"
        assert reader.original_image is not None, "the same publication carries the original"
        assert reader.original_image.pixelColor(0, 0).getRgb()[:3] == tuple(original[:3])
        assert reader.original_index == 13
        assert reader.media_time == pytest.approx(1.25), "the pair did not disturb the picture's own time"

        # A publication with the flag off is the single-picture case: both answers go back to None.
        assert channel.publish(_frame(9), 2, 2) is True
        assert reader.poll() is not None
        assert reader.original_image is None
        assert reader.original_index is None
    finally:
        if reader is not None:
            reader.release()
        channel.close()


# --- the seek request ------------------------------------------------------------------------------


def test_the_seek_block_is_sixteen_bytes_of_double_then_generation():
    assert DC.SEEK_STRUCT.format == "<dI"
    assert DC.SEEK_STRUCT.size == 12
    assert DC.SEEK_BLOCK_SIZE == 16
    assert struct.calcsize("<dI") == 12


def test_a_newer_generation_is_distinguishable_and_newest_wins():
    state = DC.SeekState(_name("seek"))
    try:
        assert state.attached and state.created
        assert state.pending() is None, "the generation seen at attach is the baseline"
        DC.write_seek(state, 30.25, 1)
        assert state.pending() == 30.25
        assert state.pending() is None, "one request is acted on once"
        # newest wins: the second request overwrites the first, there is no queue
        DC.write_seek(state, 5.0, 2)
        DC.write_seek(state, 44.75, 3)
        assert state.pending() == 44.75
        assert state.last_generation == 3
    finally:
        state.close()


def test_write_seek_leaves_a_sealed_even_marker_in_the_tail():
    """The 4 bytes after the payload were reserved padding; they are the seqlock marker now.

    A writer brackets the payload with an odd marker and then an even one, so a reader can tell a
    half-written request from a complete one (display_layout.read_seek). The old rule - the tail is never
    touched - was the contract of a block nobody had to guard; this one is stronger and is checked by the
    reader on both sides.
    """
    state = DC.SeekState(_name("tail"))
    try:
        DC.write_seek(state, 1.0, 1)
        marker = int.from_bytes(bytes(state._shm.buf[12:16]), "little")
        assert marker % 2 == 0, f"a completed write must leave an even marker, got {marker}"
        assert marker >= 2, f"a completed write must have advanced the marker, got {marker}"
    finally:
        state.close()


# --- the stager, without a device ------------------------------------------------------------------


def test_the_stager_imports_without_torch_and_answers_the_empty_cases():
    stager = DisplayStager(64, 36)
    assert stager.busy() is False
    assert stager.take() is None
    assert stager.submit(None) is False, "no frame means no copy, not an exception"
    assert stager.submit_pair(None, None) is False, "a pair needs at least a result"


class _FakeTensor:
    """The slice of a torch tensor the stager uses, over numpy: no CUDA, deterministic bytes."""

    def __init__(self, array):
        self.array = array

    @property
    def shape(self):
        return self.array.shape

    @property
    def dtype(self):
        return self.array.dtype

    def dim(self):
        return self.array.ndim

    def numel(self):
        return int(self.array.size)

    def __getitem__(self, key):
        return _FakeTensor(self.array[key])

    def permute(self, *axes):
        return _FakeTensor(self.array.transpose(axes))

    def contiguous(self):
        return self

    def reshape(self, *shape):
        return _FakeTensor(self.array.reshape(*shape))

    def expand(self, *shape):
        return _FakeTensor(np.broadcast_to(self.array, shape))

    def copy_(self, other, non_blocking=False):
        self.array[...] = other.array
        return self

    def numpy(self):
        return self.array


class _FakeEvent:
    def __init__(self):
        self.records = 0
        self.synchronised = 0

    def record(self):
        self.records += 1

    def query(self):
        return True

    def synchronize(self):
        self.synchronised += 1


class _FakeCuda:
    def __init__(self):
        self.events = []

    def is_available(self):
        return True

    def Event(self):                     # noqa: N802 - torch spelling
        event = _FakeEvent()
        self.events.append(event)
        return event


class _FakeFrame:
    def __init__(self, tensor):
        self._tensor = tensor

    def _is_raw_payload(self):
        return False


@pytest.fixture()
def fake_torch(monkeypatch):
    """A torch good enough for the stager's resize/copy path, installed only for one test."""
    fake = types.SimpleNamespace(
        uint8=np.uint8,
        cuda=_FakeCuda(),
        empty=lambda n, dtype=None, pin_memory=False: _FakeTensor(np.zeros(int(n), dtype=np.uint8)),
    )
    functional = types.SimpleNamespace(interpolate=lambda image, size=None, mode=None: image)
    fake.nn = types.SimpleNamespace(functional=functional)
    for name, module in (("torch", fake), ("torch.nn", fake.nn), ("torch.nn.functional", functional)):
        monkeypatch.setitem(sys.modules, name, module)
    # The stager reads its torch handle lazily off `utils.Frame`; point that at the fake, not at a real install.
    monkeypatch.setattr(sys.modules[DisplayStager.__module__].frame_module, "_torch", fake, raising=False)
    return fake


def test_a_pair_is_one_copy_with_the_result_first_and_one_event(fake_torch):
    """The stager stages ``result || original`` into ONE pinned buffer and records ONE event for both.

    A fake torch keeps this honest without a device: the bytes that come back are the ones the two tensors
    held, so the order is the slot's order, not a comment. One event matters as much as the order - two
    would make the loop drain the same pair twice through a single `busy()` slot.
    """
    stager = DisplayStager(2, 2)
    result = _FakeFrame(_FakeTensor(np.full((1, 3, 2, 2), 7, dtype=np.uint8)))
    original = _FakeFrame(_FakeTensor(np.full((1, 3, 2, 2), 9, dtype=np.uint8)))

    assert stager.submit_pair(result, original, time_s=1.5, original_index=42) is True
    assert stager.busy() is True
    taken = stager.take()
    assert taken is not None
    payload, fmt, width, height, stamp, has_original, index = taken
    assert (width, height, fmt) == (2, 2, 1)
    assert stamp == pytest.approx(1.5)
    assert has_original is True
    assert index == 42
    assert payload == bytes([7] * 12) + bytes([9] * 12), "the result first, the original after it, in one buffer"
    assert len(fake_torch.cuda.events) == 1 and fake_torch.cuda.events[0].records == 1, "one event for the pair"


def test_a_single_submission_answers_has_original_false(fake_torch):
    stager = DisplayStager(2, 2)
    frame = _FakeFrame(_FakeTensor(np.full((1, 3, 2, 2), 5, dtype=np.uint8)))
    assert stager.submit(frame, time_s=0.5) is True
    payload, _fmt, _width, _height, stamp, has_original, index = stager.take()
    assert payload == bytes([5] * 12), "one picture, not half of a pair"
    assert (has_original, index) == (False, None)
    assert stamp == pytest.approx(0.5)


def test_a_pair_whose_source_cannot_be_read_still_shows_the_result(fake_torch):
    """A raw-payload source costs the original, never the picture - the same rule the channel applies to a small slot."""
    stager = DisplayStager(2, 2)
    result = _FakeFrame(_FakeTensor(np.full((1, 3, 2, 2), 3, dtype=np.uint8)))
    assert stager.submit_pair(result, None, time_s=2.0, original_index=8) is True
    payload, _fmt, _width, _height, _stamp, has_original, index = stager.take()
    assert payload == bytes([3] * 12)
    assert (has_original, index) == (False, None), "no partner means no claim of one"


@pytest.mark.parametrize("source,box,expected", [
    ((1920, 1080), (640, 360), (640, 360)),      # 16:9 into a 16:9 box: exactly the box
    ((1440, 1080), (640, 360), (480, 360)),      # 4:3 fitted by height, aspect kept
    ((100, 100), (640, 360), (360, 360)),        # square fitted by the short side
    ((1, 1000), (640, 360), (1, 360)),           # degenerate width never collapses to zero
])
def test_fit_box_keeps_the_aspect_and_never_exceeds_the_box(source, box, expected):
    assert fit_box(source[0], source[1], box[0], box[1]) == expected


# --- the CLI token the pane sends ----------------------------------------------------------------


def test_the_display_size_token_is_parsed_or_refused():
    # A child interpreter with `backend/` as cwd, the way the app launches the backend: at the repo root
    # `src` is a different package, so the same import must be proved where it really runs.
    script = (
        "import argparse, importlib.util\n"
        "spec = importlib.util.spec_from_file_location('b', 'rve-backend.py')\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "assert module.parse_size('1280x720') == (1280, 720)\n"
        "assert module.parse_size('640X360') == (640, 360)\n"
        "assert module.parse_size(None) is None\n"
        "for bad in ('1280', '0x720', '1280x720x2', 'bad'):\n"
        "    try:\n"
        "        module.parse_size(bad)\n"
        "    except argparse.ArgumentTypeError:\n"
        "        continue\n"
        "    raise AssertionError('accepted ' + bad)\n"
        "print('parse ok')\n"
    )
    result = subprocess.run([sys.executable, "-c", script], cwd=os.path.join(_ROOT, "backend"),
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr[-1500:]
    assert "parse ok" in result.stdout


# --- the reader's two counters: accepted picture vs live header -------------------------------------


def test_the_readers_seq_names_the_accepted_picture_and_latest_seq_names_the_live_header():
    """`seq` is the picture handed over; `latest_seq` is the newest publication the writer announced.

    Red-before (2026-12-03): on the base commit `seq` was defined twice and the second (live-header) definition
    shadowed the first, and there was no `latest_seq` at all, so this test failed on the missing attribute and on
    `seq == 2` after a publication nobody polled. Green after: one accepted `seq`, one explicit `latest_seq`.
    """
    pytest.importorskip("PySide6")
    from src.preview.transport.channel import DisplayReader  # the app's reader, not the backend's channel

    name = _name("reader-seq")
    channel = DC.DisplayChannel(name, box=(4, 4))
    reader = None
    try:
        _ask(channel)
        assert channel.publish(_frame(7, 2, 2), 2, 2) is True
        reader = DisplayReader(name, box=(4, 4))
        reader.set_wanted(True)

        image = reader.poll()
        assert image is not None, "the first publication must be copied and handed over"
        assert reader.seq == 1, "the accepted picture is publication 1"
        assert reader.latest_seq == 1

        # The writer publishes again; nobody polls. Only the LIVE counter may move: the identity of the picture
        # the reader still holds is publication 1, which is what the pane's shown() must keep naming.
        assert channel.publish(_frame(9, 2, 2), 2, 2) is True
        assert reader.latest_seq == 2
        assert reader.seq == 1, "a publication nobody polled cannot rename the accepted picture"
        assert reader.poll() is not None, "the next tick takes the newer publication"
        assert reader.seq == 2
        assert reader.latest_seq == 2
    finally:
        if reader is not None:
            reader.release()
        channel.close()
