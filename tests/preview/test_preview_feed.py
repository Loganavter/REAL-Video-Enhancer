"""The pane's feed: one picture, its identity, its drop count and its seek slot - without a render.

Four facts that only make sense together are pinned here, in the order the module's docstring states them:

* **latest-wins**: an accepted picture that nobody read before the next one arrived is one drop, and the feed
  holds exactly one picture (nothing is queued, so a slow pane never replays an old frame);
* **the identity is the feed's**: `shown`/`shown_time` name the picture `image()` returns, captured from the
  reader at the moment it was accepted - moving the reader's counter afterwards must not rename it;
* **no block, no crash**: a feed that never attached answers `False`/`None` and writes nothing;
* **the seek slot is the reader's**: `request_seek`/`seek_generation` are the reader's newest-wins generation.

The fakes are a stub reader (identity attributes, one pending picture, the seek slot) for the rules, plus one
hand-written block read by the real `DisplayReader` so "the identity comes from the block the writer fills" is
not only a property of the stub.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest

_ROOT = str(Path(__file__).resolve().parents[2])
# The suite puts the backend root first, which makes `src` the backend package. The app owns its own `src` (the
# feed lives under it), so for this module the app root goes first - the same dance `test_display_wiring.py` does.
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
# The app's optional runtime imports: stub them ONLY when the interpreter does not have them, so this module never
# shadows a real install for the rest of the suite (the page imports the whole window module).
try:  # pragma: no cover - the branch taken depends on the interpreter
    import cpuinfo  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    _cpuinfo = types.ModuleType("cpuinfo")
    _cpuinfo.get_cpu_info = lambda *args, **kwargs: {}
    sys.modules["cpuinfo"] = _cpuinfo
try:  # pragma: no cover
    import pypresence  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    _presence = types.ModuleType("pypresence")
    _presence.Presence = object
    sys.modules["pypresence"] = _presence

pytest.importorskip("PySide6")

from PySide6.QtGui import QColor, QImage  # noqa: E402

from src.ui.render import shared_flag
from src.ui.tabs.ProcessTab import ProcessTab  # noqa: E402
from src.preview.transport.channel import (  # noqa: E402
    DISPLAY_FLAG_HAS_ORIGINAL,
    DISPLAY_FMT_RGB888,
    DISPLAY_HEADER,
    DISPLAY_HEADER_SIZE,
    DISPLAY_TIME_UNSET,
)
from src.preview.transport.feed import PreviewFeed  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH

_SEGMENT_COUNTER = 0


def _segment_name(slug: str) -> str:
    """A fresh segment name; the pid and a counter keep parallel runs out of each other's blocks."""
    global _SEGMENT_COUNTER
    _SEGMENT_COUNTER += 1
    return f"/rve-preview-feed-{slug}-{os.getpid()}-{_SEGMENT_COUNTER}"


def _drop_block(block) -> None:
    """Close a test block the reader may already have unlinked, without upsetting the resource tracker."""
    if block is None:
        return
    try:
        block.close()
    except Exception:
        pass
    try:
        block.unlink()
    except FileNotFoundError:
        pass


def _picture(width: int = 2, height: int = 2) -> QImage:
    return QImage(width, height, QImage.Format.Format_RGB888)


class _StubReader:
    """`DisplayReader` as the feed reads it: the identity attributes, one pending picture, the seek slot.

    `publish` stands for the writer's publish plus the reader's next poll: the stub names the picture it is
    about to hand over (`seq`, `media_time`) exactly where the real reader took those two fields off the header.
    """

    def __init__(self, *, attached: bool = True, generation: int = 0) -> None:
        self.attached = bool(attached)
        self.seq = 0
        self.latest_seq = 0
        self.media_time = None
        self.seek_answer = None
        self.original_image = None
        self.original_index = None
        self.generation = int(generation)
        self.wants: list[bool] = []
        self.seeks: list[float] = []
        self.released = False
        self._next = None

    def publish(self, image, *, seq: int | None = None, media_time: float | None = None,
                seek_answer: int | None = None, original=None,
                original_index: int | None = None) -> None:
        if seq is not None:
            self.seq = int(seq)
            self.latest_seq = int(seq)
        self.media_time = media_time
        self.seek_answer = seek_answer
        # What a real reader holds beside the picture: the pair's other half, or None for a single publication.
        self.original_image = original
        self.original_index = None if original is None else original_index
        self._next = image

    def poll(self):
        image, self._next = self._next, None
        return image

    def set_wanted(self, wanted: bool) -> None:
        self.wants.append(bool(wanted))

    def request_seek(self, seconds: float) -> int:
        self.seeks.append(float(seconds))
        self.generation = (self.generation + 1) & 0xFFFFFFFF
        return self.generation

    def seek_generation(self) -> int:
        return self.generation

    def release(self) -> None:
        self.released = True


def _feed(reader) -> PreviewFeed:
    feed = PreviewFeed(_segment_name("stub"), box=(2, 2), reader=reader)
    assert feed.attach() is True
    return feed


# --- latest-wins -----------------------------------------------------------------------------------


def test_a_polled_picture_is_the_one_picture_and_carries_its_identity():
    reader = _StubReader()
    feed = _feed(reader)
    picture = _picture()

    reader.publish(picture, seq=41, media_time=1.25)

    assert feed.poll() is True
    assert feed.image() is picture
    assert feed.shown() == ("seq", 41)
    assert feed.shown_time() == pytest.approx(1.25)
    assert feed.dropped() == 0, "nothing was replaced: the first picture is not a drop"


def test_the_seek_answer_is_captured_beside_the_time_and_cleared_by_a_streaming_frame():
    """`shown_seek` is the identity a seek closes on; `None` is a streaming frame, not a missing value.

    The pair exists because the streaming path names every frame it draws: a media time alone cannot say whether the
    picture ANSWERS the request (measured 2026-11-24: a press at 1.888 s was closed by the streaming frame at 4.046 s).
    """
    reader = _StubReader()
    feed = _feed(reader)

    reader.publish(_picture(), seq=97, media_time=3.962)                  # the last streaming picture
    assert feed.poll() is True
    assert feed.shown_seek() is None, "a streaming frame answers no seek"

    reader.publish(_picture(), seq=98, media_time=1.888, seek_answer=7)   # the answer to request 7
    assert feed.poll() is True
    assert (feed.shown(), feed.shown_time(), feed.shown_seek()) == (("seq", 98), pytest.approx(1.888), 7)

    reader.publish(_picture(), seq=99, media_time=4.0)                    # streaming resumes: answers none
    assert feed.poll() is True
    assert feed.shown_seek() is None

    feed.detach()
    assert feed.shown_seek() is None, "a detached feed forgets the answer with the picture"


def test_a_picture_replaced_before_anyone_took_it_is_one_drop():
    reader = _StubReader()
    feed = _feed(reader)
    first, second = _picture(), _picture()

    reader.publish(first, seq=1, media_time=0.5)
    assert feed.poll() is True
    reader.publish(second, seq=2, media_time=1.0)
    assert feed.poll() is True

    assert feed.dropped() == 1, "the picture nobody read was replaced: one drop"
    assert feed.image() is second, "latest wins: the feed holds the newest picture, not a queue"
    assert feed.shown() == ("seq", 2)
    assert feed.poll() is False, "nothing else is waiting - the older picture was not kept behind the newer one"
    assert feed.dropped() == 1


def test_a_taken_picture_is_not_a_drop_when_the_next_one_replaces_it():
    reader = _StubReader()
    feed = _feed(reader)

    reader.publish(_picture(), seq=1, media_time=0.0)
    assert feed.poll() is True
    assert feed.image() is not None, "reading the picture is taking it"

    reader.publish(_picture(), seq=2, media_time=0.5)
    assert feed.poll() is True

    assert feed.dropped() == 0, "a picture somebody already had is replaced, not dropped"


def test_the_drop_count_is_a_count_of_the_run_and_not_of_the_hold():
    reader = _StubReader()
    feed = _feed(reader)
    for seq in (1, 2, 3):
        reader.publish(_picture(), seq=seq, media_time=None)
        assert feed.poll() is True
    assert feed.dropped() == 2, "two of the three were replaced before anyone read them"

    assert feed.image() is not None
    assert feed.dropped() == 2, "reading the picture does not clear the drop bookkeeping"


def test_the_picture_changed_signal_fires_once_per_accepted_picture():
    reader = _StubReader()
    feed = _feed(reader)
    seen = []
    feed.picture_changed.connect(lambda: seen.append(True))

    reader.publish(_picture(), seq=1, media_time=None)
    assert feed.poll() is True
    assert len(seen) == 1

    assert feed.poll() is False, "nothing new is not an accepted picture"
    assert len(seen) == 1

    reader.publish(_picture(), seq=2, media_time=None)
    assert feed.poll() is True
    assert len(seen) == 2


# --- the identity belongs to the feed --------------------------------------------------------------


def test_the_identity_is_captured_when_the_picture_is_accepted():
    reader = _StubReader()
    feed = _feed(reader)

    reader.publish(_picture(), seq=7, media_time=2.5)
    assert feed.poll() is True

    # The reader moves on (the writer published again) before the pane reads the picture: the identity must still
    # name the picture the pane is holding, never the one that replaced it in the block.
    reader.seq = 99
    reader.media_time = 9.0
    assert feed.shown() == ("seq", 7)
    assert feed.shown_time() == pytest.approx(2.5)


class _LatePublicationReader:
    """A publication that landed after `poll` copied the picture but before the feed named it.

    `seq` is the picture handed over (what the fixed reader's `seq` means); `latest_seq` is the live header counter.
    `poll` returns one picture and then bumps `latest_seq`, the race the shadowing property made visible to `_accept`.
    """

    attached = True

    def __init__(self, picture) -> None:
        self.seq = 7
        self.latest_seq = 7
        self.media_time = 1.25
        self.seek_answer = None
        self._picture = picture

    def poll(self):
        image, self._picture = self._picture, None
        self.latest_seq = 8          # a newer publication, never copied or polled
        return image


def test_a_newer_publication_never_renames_the_picture_the_feed_holds():
    """`shown()` stays on the accepted seq; the new publication is visible only through `latest_seq()`.

    Red-before (2026-12-03): on the base commit the feed had no `latest_seq()` accessor, so this test failed there;
    the reader's `seq` could also be the newer header counter because the live property shadowed the accepted one.
    Green after: `shown()` is the picture in hand, `latest_seq()` is the writer's newest announcement.
    """
    picture = _picture()
    reader = _LatePublicationReader(picture)
    feed = _feed(reader)

    assert feed.poll() is True
    assert feed.image() is picture
    assert feed.shown() == ("seq", 7)
    assert feed.shown_time() == pytest.approx(1.25)
    assert reader.latest_seq == 8, "the writer announced a newer publication after the copy"
    assert feed.latest_seq() == 8, "the newer counter is exposed explicitly, never as shown()"
    assert feed.shown() == ("seq", 7), "naming the newer publication is the bug this pins"


def test_before_the_first_picture_the_feed_names_nothing():
    reader = _StubReader()
    feed = _feed(reader)
    assert feed.image() is None
    assert feed.shown() is None
    assert feed.shown_time() is None
    assert feed.original() is None
    assert feed.original_index() is None
    assert feed.dropped() == 0


# --- the pair: the same publication carries the original beside the result [p4-pair] ----------------


def test_the_original_is_captured_beside_the_result_and_cleared_by_a_single_publication():
    """`original()`/`original_index()` name the OTHER half of the picture `image()` returns.

    They are read at acceptance, with the identity, so a publication that lands afterwards cannot pair the
    held picture with a newer frame's original. A publication with the flag off (a forced seek frame, a
    writer with no source) answers None for both - never a stale pair.
    """
    reader = _StubReader()
    feed = _feed(reader)
    result, original = _picture(), _picture()

    reader.publish(result, seq=5, media_time=1.0, original=original, original_index=5)
    assert feed.poll() is True
    assert feed.image() is result
    assert feed.original() is original
    assert feed.original_index() == 5
    assert feed.shown() == ("seq", 5)

    reader.publish(_picture(), seq=6, media_time=1.5)          # flag off: a single picture
    assert feed.poll() is True
    assert feed.original() is None
    assert feed.original_index() is None

    # A reader moving on does not rename the pair the feed holds.
    reader.publish(_picture(), seq=7, media_time=2.0, original=_picture(), original_index=7)
    assert feed.poll() is True
    reader.original_image = None
    reader.original_index = 99
    assert feed.original_index() == 7, "the accepted pair's index, not the reader's newer one"


def test_detaching_forgets_the_original_with_the_picture():
    reader = _StubReader()
    feed = _feed(reader)
    reader.publish(_picture(), seq=1, media_time=0.0, original=_picture(), original_index=1)
    assert feed.poll() is True
    feed.detach()
    assert feed.original() is None
    assert feed.original_index() is None


# --- no reader, no crash ---------------------------------------------------------------------------


def test_a_feed_that_never_attached_polls_nothing_and_names_nothing():
    feed = PreviewFeed(_segment_name("none"), box=(2, 2))
    assert feed.attached is False
    assert feed.poll() is False
    assert feed.image() is None
    assert feed.shown() is None
    assert feed.shown_time() is None
    assert feed.original() is None
    assert feed.original_index() is None
    assert feed.dropped() == 0
    assert feed.request_seek(3.0) == 0, "no block, no request - never a write into somebody else's slot"
    assert feed.seek_generation() == 0


def test_a_reader_that_cannot_attach_is_refused_rather_than_used():
    reader = _StubReader(attached=False)
    feed = PreviewFeed(_segment_name("refused"), box=(2, 2), reader=reader)

    assert feed.attach() is False
    assert feed.attached is False
    reader.publish(_picture(), seq=3, media_time=None)
    assert feed.poll() is False, "a block that is not usable is not polled"
    assert feed.image() is None


# --- the seek slot is the reader's -----------------------------------------------------------------


def test_the_seek_request_is_the_readers_newest_wins_generation():
    reader = _StubReader(generation=7)
    feed = _feed(reader)

    assert feed.seek_generation() == 7
    assert feed.request_seek(3.5) == 8
    assert reader.seeks == [pytest.approx(3.5)], "the feed writes through the reader's block"
    assert feed.seek_generation() == 8
    assert feed.request_seek(5.25) == 9


def test_the_wanted_byte_goes_to_the_reader():
    reader = _StubReader()
    feed = _feed(reader)
    assert feed.wanted() is False
    feed.set_wanted(True)
    assert reader.wants[-1] is True
    assert feed.wanted() is True
    feed.set_wanted(False)
    assert reader.wants[-1] is False


def test_detaching_releases_the_reader_and_forgets_the_picture():
    reader = _StubReader()
    feed = _feed(reader)
    reader.publish(_picture(), seq=1, media_time=None)
    assert feed.poll() is True

    feed.detach()
    assert reader.released is True
    assert feed.attached is False
    assert feed.image() is None
    assert feed.poll() is False
    feed.detach()                       # safe twice


# --- the pane paints from the feed -----------------------------------------------------------------


class _PaneStub:
    """The pane's two calls the frame handler makes, without a window."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def set_frame(self, image, *, gui_ms=None, index=None, seq=None, media_time=None, generation=None) -> None:
        self.calls.append((image, seq, media_time))

    def set_progress(self, **values) -> None:
        pass


def test_the_panes_frame_handler_takes_the_picture_and_identity_from_the_feed():
    """`picture_changed` carries nothing: the slot must read both off the feed, and its default argument is what
    lets a no-argument signal reach a handler that also serves a caller holding the image already."""
    reader = _StubReader()
    feed = _feed(reader)
    pane = _PaneStub()
    tab = types.SimpleNamespace(
        _feed=feed,
        _display=reader,
        page_handles=types.SimpleNamespace(proc=types.SimpleNamespace(previewLabel=pane)),
        _preview_paused=False,
        _display_seek_pending=False,
        _seek_pressed_at=None,
        currentFrame=0,
        max_value=0,
        _result_playhead=lambda: 0.0,
        _clip_duration=lambda: 0.0,
    )
    feed.picture_changed.connect(types.MethodType(ProcessTab._on_display_frame, tab))

    picture = _picture()
    reader.publish(picture, seq=12, media_time=1.5)
    assert feed.poll() is True

    assert pane.calls, "the feed's signal reached the pane's handler"
    image, seq, media_time = pane.calls[-1]
    assert image is picture
    assert seq == 12
    assert media_time == pytest.approx(1.5)

    # The reader moving on must not rename the picture the pane is holding.
    reader.seq = 40
    reader.media_time = 4.0
    handler = types.MethodType(ProcessTab._on_display_frame, tab)
    handler()
    assert pane.calls[-1][1:] == (12, pytest.approx(1.5))


# --- the same rules over a real block ---------------------------------------------------------------


def test_the_identity_is_read_off_the_block_the_writer_fills():
    """No stub reader: a hand-written block, read by the real `DisplayReader`."""
    width, height = 4, 2
    name = _segment_name("block")
    block = shared_flag.create(name, DISPLAY_HEADER_SIZE + 2 * width * height * 3)
    feed = PreviewFeed(name, box=(width, height), seek_name=name + "_seek")
    try:
        assert feed.attach() is True
        pixels = bytes(((index * 17) & 0xFF) for index in range(width * height * 3))
        _write_frame(block, seq=1, width=width, height=height, pixels=pixels, media_time=2.5)
        feed.set_wanted(True)

        assert feed.poll() is True
        image = feed.image()
        assert isinstance(image, QImage)
        assert (image.width(), image.height()) == (width, height)
        assert image.pixelColor(0, 0) == QColor(pixels[0], pixels[1], pixels[2])
        assert feed.shown() == ("seq", 1)
        assert feed.shown_time() == pytest.approx(2.5)
        assert feed.dropped() == 0

        # A streaming publish names no time: the identity follows the NEW picture, and the time goes back to None.
        second = bytes(((index * 31 + 5) & 0xFF) for index in range(width * height * 3))
        _write_frame(block, seq=2, width=width, height=height, pixels=second, media_time=None)
        assert feed.poll() is True
        assert feed.shown() == ("seq", 2)
        assert feed.shown_time() is None
        assert feed.image().pixelColor(0, 0) == QColor(second[0], second[1], second[2])
        assert feed.dropped() == 0, "the first picture was read before the second landed"

        assert feed.poll() is False, "an unchanged sequence is no picture"
    finally:
        feed.detach()
        _drop_block(block)


def test_the_pair_is_read_off_the_block_the_writer_fills():
    """A hand-written pair, read by the real `DisplayReader` through the feed: both halves, and the index.

    The single-picture block the test above uses is deliberately NOT replaced when the reader attaches to it:
    a block sized before the pair layout still works, its publication just says `has_original` is off.
    """
    width, height = 4, 2
    picture = width * height * 3
    name = _segment_name("pair-block")
    block = shared_flag.create(name, DISPLAY_HEADER_SIZE + 2 * 2 * picture)   # a slot holds the pair
    feed = PreviewFeed(name, box=(width, height), seek_name=name + "_seek")
    try:
        assert feed.attach() is True
        result = bytes(((index * 17) & 0xFF) for index in range(picture))
        original = bytes(((index * 29 + 3) & 0xFF) for index in range(picture))
        _write_frame(block, seq=1, width=width, height=height, pixels=result, media_time=2.5,
                     original=original, original_index=41)
        feed.set_wanted(True)

        assert feed.poll() is True
        image = feed.image()
        assert image.pixelColor(0, 0) == QColor(result[0], result[1], result[2])
        assert feed.original() is not None, "the same publication carried the original"
        assert feed.original().pixelColor(0, 0) == QColor(original[0], original[1], original[2])
        assert feed.original_index() == 41
        assert feed.shown_time() == pytest.approx(2.5)

        # The result unchanged, the flag off: the original goes back to None - a seek frame's shape.
        second = bytes(((index * 31 + 5) & 0xFF) for index in range(picture))
        _write_frame(block, seq=2, width=width, height=height, pixels=second, media_time=None)
        assert feed.poll() is True
        assert feed.image().pixelColor(0, 0) == QColor(second[0], second[1], second[2])
        assert feed.original() is None
        assert feed.original_index() is None
    finally:
        feed.detach()
        _drop_block(block)


def _write_frame(block, *, seq: int, width: int, height: int, pixels: bytes,
                 media_time: float | None, original: bytes | None = None,
                 original_index: int | None = None) -> None:
    """Write a header and one payload the way the renderer does: payload into `(seq - 1) & 1`, then the header.

    A `media_time` of None writes the sentinel the writer packs when it cannot name the picture. `original`
    writes the pair: the result in `pixels`, the original right after it, and the flag that promises it.
    """
    slot = (seq - 1) & 1
    picture = width * height * 3
    slot_size = (len(block.buf) - DISPLAY_HEADER_SIZE) // 2       # the block is the authority, as in the reader
    assert slot_size >= picture, "the block cannot hold the publication this helper writes"
    start = DISPLAY_HEADER_SIZE + slot * slot_size
    assert len(pixels) == picture
    block.buf[start:start + picture] = pixels
    flags = 0
    index = 0
    if original is not None:
        assert len(original) == picture
        assert slot_size >= 2 * picture, "a pair needs a slot that holds both pictures"
        block.buf[start + picture:start + 2 * picture] = original
        flags = DISPLAY_FLAG_HAS_ORIGINAL
        index = int(original_index or 0)
    stamp = DISPLAY_TIME_UNSET if media_time is None else float(media_time)
    DISPLAY_HEADER.pack_into(block.buf, 0, seq, width, height, DISPLAY_FMT_RGB888, 0, flags, 0, stamp, index)


# --- wave B2: the display-feed poll copies each picture once and owns the pixels ---------------------

def test_display_reader_poll_copies_each_picture_once_and_owns_its_pixels(monkeypatch):
    """B2: `DisplayReader.poll` builds each picture with ONE owned copy (no intermediate bytes copy).

    The payload is read directly from the shared slot into the QImage's own copy; the pixels must survive the
    source buffer being overwritten and dropped, and the pair must cost two owned copies, not four.
    """
    import builtins

    from src.preview.transport import channel as channel_module

    width, height = 4, 2
    picture_bytes = width * height * 3
    name = _segment_name("poll-copies")
    block = shared_flag.create(name, DISPLAY_HEADER_SIZE + 2 * 2 * picture_bytes)
    reader = None
    real_qimage = channel_module.QImage
    qimage_copies: list[bool] = []
    byte_copies: list[int] = []

    class _CountingQImage:
        Format = real_qimage.Format

        def __init__(self, *args, **kwargs):
            self._image = real_qimage(*args, **kwargs)

        def copy(self, *args, **kwargs):
            qimage_copies.append(True)
            return self._image.copy(*args, **kwargs)

    def _counting_bytes(value=0, *args, **kwargs):
        try:
            byte_copies.append(len(value))
        except TypeError:
            byte_copies.append(-1)
        return builtins.bytes(value, *args, **kwargs)

    monkeypatch.setattr(channel_module, "QImage", _CountingQImage)
    monkeypatch.setattr(channel_module, "bytes", _counting_bytes, raising=False)
    try:
        result = bytes(((index * 17) & 0xFF) for index in range(picture_bytes))
        original = bytes(((index * 29 + 3) & 0xFF) for index in range(picture_bytes))
        _write_frame(block, seq=1, width=width, height=height, pixels=result, media_time=2.5,
                     original=original, original_index=41)
        reader = channel_module.DisplayReader(name, box=(width, height))
        assert reader.attached
        reader.set_wanted(True)
        emitted: list = []
        reader.display_frame.connect(emitted.append)

        image = reader.poll()
        assert image is not None and emitted == [image]
        assert byte_copies == [], f"poll copied payloads through intermediate bytes: {byte_copies}"
        assert len(qimage_copies) == 2, "one owned copy for the result and one for the original"

        second_name = bytes(((index * 31 + 5) & 0xFF) for index in range(picture_bytes))
        _write_frame(block, seq=2, width=width, height=height, pixels=second_name, media_time=None)
        single = reader.poll()
        assert single is not None
        assert byte_copies == [], f"a single publication also bypassed intermediate bytes: {byte_copies}"
        assert len(qimage_copies) == 3, "a single publication is one owned copy"
        assert reader.original_image is None and reader.original_index is None

        # Overwrite every payload byte and drop the block: an owned QImage must still draw the pixels it copied.
        payload_start = DISPLAY_HEADER_SIZE
        block.buf[payload_start:] = bytes(len(block.buf) - payload_start)
        assert image.pixelColor(0, 0) == QColor(result[0], result[1], result[2])
        assert single.pixelColor(0, 0) == QColor(second_name[0], second_name[1], second_name[2])

        pair_name = _segment_name("poll-copies-pair")
        pair_block = shared_flag.create(pair_name, DISPLAY_HEADER_SIZE + 2 * 2 * picture_bytes)
        pair_reader = None
        try:
            _write_frame(pair_block, seq=1, width=width, height=height, pixels=result, media_time=2.5,
                         original=original, original_index=41)
            pair_reader = channel_module.DisplayReader(pair_name, box=(width, height))
            pair_reader.set_wanted(True)
            pair_image = pair_reader.poll()
            pair_original = pair_reader.original_image
            assert pair_image is not None and pair_original is not None
            pair_start = DISPLAY_HEADER_SIZE
            pair_block.buf[pair_start:] = bytes(len(pair_block.buf) - pair_start)
            pair_reader.release()
            pair_reader = None
            _drop_block(pair_block)
            pair_block = None
            assert pair_image.pixelColor(0, 0) == QColor(result[0], result[1], result[2])
            assert pair_original.pixelColor(0, 0) == QColor(original[0], original[1], original[2])
        finally:
            if pair_reader is not None:
                pair_reader.release()
            _drop_block(pair_block)
        reader.release()
        reader = None
        _drop_block(block)
        block = None
        assert image.pixelColor(0, 0) == QColor(result[0], result[1], result[2])
    finally:
        if reader is not None:
            reader.release()
        _drop_block(block)


def test_display_reader_drops_a_torn_copy_when_the_sequence_moves_mid_poll(monkeypatch):
    """The seq re-read after the copies still refuses a publication that landed while the slot was read."""
    import struct

    from src.preview.transport import channel as channel_module

    width, height = 4, 2
    picture_bytes = width * height * 3
    name = _segment_name("poll-torn")
    block = shared_flag.create(name, DISPLAY_HEADER_SIZE + 2 * picture_bytes)
    reader = None
    real_qimage = channel_module.QImage
    copy_count = [0]

    class _TornQImage:
        Format = real_qimage.Format

        def __init__(self, *args, **kwargs):
            self._image = real_qimage(*args, **kwargs)

        def copy(self, *args, **kwargs):
            copy_count[0] += 1
            return self._image.copy(*args, **kwargs)

    mutated = [False]

    def _bump_sequence():
        if not mutated[0]:
            mutated[0] = True
            struct.pack_into("<I", block.buf, 0, 2)

    def _torn_bytes(value=0, *args, **kwargs):
        copied = bytes(value, *args, **kwargs)
        _bump_sequence()
        return copied

    real_copy = _TornQImage.copy

    def _torn_copy(self, *args, **kwargs):
        _bump_sequence()
        return real_copy(self, *args, **kwargs)

    _TornQImage.copy = _torn_copy
    monkeypatch.setattr(channel_module, "bytes", _torn_bytes, raising=False)
    monkeypatch.setattr(channel_module, "QImage", _TornQImage)
    try:
        pixels = bytes(((index * 7) & 0xFF) for index in range(picture_bytes))
        _write_frame(block, seq=1, width=width, height=height, pixels=pixels, media_time=1.0)
        reader = channel_module.DisplayReader(name, box=(width, height))
        reader.set_wanted(True)
        emitted: list = []
        reader.display_frame.connect(emitted.append)

        assert reader.poll() is None, "a publication that moved during the copy is dropped, not painted"
        assert emitted == []
        assert reader.seq == 0, "the refused copy did not advance the accepted sequence"
        assert mutated[0], "the sequence moved during the poll (or shared-buffer read) itself"
    finally:
        if reader is not None:
            reader.release()
        _drop_block(block)


def test_process_tab_planes_helpers_forward_queue_frames_without_qimage(monkeypatch):
    """Wave B2 glue: the page answers the GPU-pane capability and routes planar frames to the existing planes funnel."""
    import types

    from src.ui.tabs import ProcessTab as page_module

    class _GpuPane:
        def set_frame(self, *args, **kwargs) -> None:
            pass

    class _RasterPane:
        def setPixmap(self, *args, **kwargs) -> None:
            pass

    planar_seen: list[tuple] = []
    image_seen: list[tuple] = []

    def planar_spy(page, pane, planes, strides, width, height, **kwargs):
        planar_seen.append((planes, strides, width, height, kwargs))

    def image_spy(page, pane, moment, image, **kwargs):
        image_seen.append((moment, image, kwargs))

    monkeypatch.setattr(page_module, "_pane_result_planes", planar_spy)
    monkeypatch.setattr(page_module, "_pane_result", image_spy)

    gpu_page = types.SimpleNamespace(page_handles=types.SimpleNamespace(
        proc=types.SimpleNamespace(previewLabel=_GpuPane())), _result_generation=5)
    raster_page = types.SimpleNamespace(page_handles=types.SimpleNamespace(
        proc=types.SimpleNamespace(previewLabel=_RasterPane())), _result_generation=5)
    assert ProcessTab.pane_prefers_planes(gpu_page) is True
    assert ProcessTab.pane_prefers_planes(raster_page) is False

    planes = (bytes(8), bytes(2), bytes(2))
    ProcessTab.show_picture_planes(
        gpu_page, "queue", 1.25, planes, (4, 2, 2), 4, 4, index=3, epoch=5,
        origin="INPUT", instance_id=7, format="yuv420p10le",
        color_space="bt709", color_range="tv")
    assert len(planar_seen) == 1 and image_seen == []
    got_planes, got_strides, got_w, got_h, kw = planar_seen[0]
    assert got_planes == planes and got_strides == (4, 2, 2) and (got_w, got_h) == (4, 4)
    assert kw["source"] == "queue" and kw["pts"] == 1.25 and kw["index"] == 3
    assert kw["epoch"] == 5 and kw["origin"] == "INPUT" and kw["instance_id"] == 7
    assert kw["format"] == "yuv420p10le" and kw["color_space"] == "bt709" and kw["color_range"] == "tv"

    # The fallback descriptor path: a planar picture object handed to `show_picture` also routes to planes.
    descriptor = types.SimpleNamespace(
        format="yuv420p", width=4, height=4, planes=planes, strides=(4, 2, 2),
        color_space="bt709", color_range="tv", origin="INPUT", instance_id=7)
    ProcessTab.show_picture(gpu_page, "queue", 2.0, descriptor, index=4, epoch=5)
    assert len(planar_seen) == 2 and image_seen == []
    assert planar_seen[-1][4]["pts"] == 2.0 and planar_seen[-1][4]["format"] == "yuv420p"

    # A QImage path still reaches `_pane_result` (the one-shot still and the raster fallback are unchanged).
    image = object()
    ProcessTab.show_picture(gpu_page, "queue", 3.0, image, index=5)
    assert len(image_seen) == 1 and image_seen[0][1] is image
