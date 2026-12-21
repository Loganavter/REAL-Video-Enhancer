"""The composited-frame display channel: one writer (the renderer), one reader (the window pane).

This is *not* the deleted 640x360 thumbnail channel. The pane sizes this block to its own box before the
render starts, and the renderer publishes into it only while the pane says it wants frames
(``wanted != 0``) - a run with no viewer attached pays one byte read per frame and nothing else.

Layout (little-endian; described once as field tables in ``display_layout.py`` beside this file, and derived
from there by both this writer and the pane's reader, whose byte-identical copy of the description lives in
``src/preview/transport/display_layout.py`` - the table below is this module's map of it, not a second
authority)::

    offset  size  field
    0       4     seq      uint32   bumped AFTER the payload is in place; the newest complete
                                    slot is ``(seq - 1) & 1``
    4       2     width    uint16   width of ONE picture in the newest slot (box fit, aspect kept)
    6       2     height   uint16
    8       1     fmt      uint8    1 = interleaved RGB888
    9       1     wanted   uint8    0 = the viewer is not asking; the writer publishes nothing
    10      1     flags    uint8    bit 0 = this picture ANSWERS a seek request (see `DISPLAY_FLAG_SEEK_ANSWER`);
                                    bit 1 = the slot ALSO holds the original this picture came from
                                    (see `DISPLAY_FLAG_HAS_ORIGINAL`)
    11      4     reserved uint32   the seek generation this picture answers, 0 when it answers none
    15      8     time     double   media time of the picture in the newest slot, seconds;
                                    ``TIME_UNSET`` (-1) when the writer cannot name it
    23      4     original_index uint32  which source frame the ORIGINAL half is, in the render's own
                                    frame count; 0 when the slot holds no original
    27      ...   two payload slots, each ``2 * box_w * box_h * 3`` bytes

(``struct.Struct("<IHHBBBI d I")``: four-byte seq, two shorts, three bytes, the reserved word, the media
time, then the pair's index - 27 bytes. ``wanted`` is the byte at 9, which is the one offset both sides
must agree on by name.)

**One slot carries a pair.** The renderer holds both pictures of a compare at the same moment - the
composite it produced (``result``) and the input frame it came from (``original``) - and a slot holds
``result || original``, each ``width * height * 3`` bytes of RGB888. The result comes FIRST on purpose: a
reader that predates the pair (or one that never looks at the flag) copies the first picture and still
draws exactly what it drew before, so growing the slot is compatible with both sides. ``flags`` bit 1 says
whether the second half is there at all, and ``original_index`` names the source frame it is; with the bit
clear both halves-readers answer "none" and the slot is one picture, as it always was. A single picture
(the forced seek frame, which has no pair) therefore costs nothing: its slot is the same buffer, half used.

Before this layout the block was two slots of one picture each and the pair travelled in a SECOND segment
(``/image_source<pid>``), published one call after the result - two blocks, no way to tell that the halves
belonged to the same moment. That segment is gone: the display block now holds both halves, and no reader
in the tree opens it (the pair's flag says whether a slot holds the original).

The writer fills slot ``seq & 1``, then writes the header with ``seq + 1``. Two slots exist so the
reader can read the slot the writer is not filling; the reader re-reads ``seq`` after the copy and drops
the picture when it moved, so a publication that landed mid-copy costs a tick instead of a mixed frame.

The seek request block (16 bytes, `SeekState`) rides on the same machinery: ``<dI`` =
``requested_seconds`` (double) + ``generation`` (uint32), newest wins, one slot. Its 4 trailing bytes are
no longer spare: they carry the seqlock word `display_layout.publish_seek` writes (odd while the payload
is written, the next even value last), which is what lets `SeekState.pending` refuse a half-written pair
instead of pairing one request's seconds with another request's generation.

The render status (``STATUS``, `StatusChannel`) lives in a **second, pid-scoped segment**
(``/status_state<pid>``) instead of a block appended to this header. Why: the header above is a pixel
contract whose offsets are pinned byte for byte by `tests/test_display_channel.py` and whose
payload slots start at ``HEADER_SIZE`` - growing it moves every payload, and one wrong offset draws a
torn picture instead of raising. A status record is a handful of counters written once per frame; it
does not deserve that blast radius. One extra attach per process buys an untouched frame contract and
a block that can be read (and torn-read-checked) on its own.

The status record is a seqlock: ``generation`` is bumped to an ODD value before the fields are written
and to the next EVEN value after they are in place, and the even value is written LAST. A reader takes
``generation`` before and after the fields and only accepts an even generation that did not move; a
writer that starts or finishes between those two reads makes the value move (or turns it odd), so a
mixed record is refused rather than reported. The seek request block uses the same pattern (see above).
"""

from __future__ import annotations

import os
import math
import struct
import threading

from . import display_layout as _layout

#: `flags` bit 0: the picture in the newest slot is the answer to a seek request, and `reserved` holds that
#: request's generation. The pane needs the pair because a sequence number proves a NEW picture, not the ONE it asked
#: for: the streaming path names every frame it draws, so "the first picture with a media time" stopped meaning "the
#: seek's answer" the day streaming frames got names (measured 2026-11-24: a press at 1.888 s closed on the streaming
#: frame at 4.046 s, +2.158 s off, because that frame carried a time too).
DISPLAY_FLAG_SEEK_ANSWER = _layout.FLAG_SEEK_ANSWER

#: `flags` bit 1: the slot holds the ORIGINAL picture after the result. The renderer has both halves at the
#: same moment (`frame` and the `source_frame` it came from), and one publication is the only way to promise the
#: pane that the halves belong to the same moment: published separately, a poll could pair a result with a
#: different frame's original. The bit is off for a single picture (a forced seek frame has no pair) and for a
#: block too small to hold two pictures - the result is still the first half, so it always survives.
DISPLAY_FLAG_HAS_ORIGINAL = _layout.FLAG_HAS_ORIGINAL

#: How many pictures one slot can hold: the result, then the original. One, not two, when the flag is off.
PICTURES_PER_SLOT = _layout.PICTURES_PER_SLOT

#: The header, derived from `display_layout.HEADER_FIELDS` (27 bytes: four-byte seq, two shorts, three bytes,
#: the reserved word, the media time, then the pair's index). A reader that assumed a 15-byte header would read
#: the slots 12 bytes early; both sides derive `HEADER_SIZE` from the field table, never hard-code it.
HEADER = _layout.HEADER
HEADER_SIZE = _layout.HEADER_SIZE

OFFSET_SEQ = _layout.HEADER_OFFSETS["seq"]
OFFSET_WIDTH = _layout.HEADER_OFFSETS["width"]
OFFSET_HEIGHT = _layout.HEADER_OFFSETS["height"]
OFFSET_FMT = _layout.HEADER_OFFSETS["fmt"]
OFFSET_WANTED = _layout.HEADER_OFFSETS["wanted"]
OFFSET_FLAGS = _layout.HEADER_OFFSETS["flags"]
OFFSET_RESERVED = _layout.HEADER_OFFSETS["reserved"]
OFFSET_TIME = _layout.HEADER_OFFSETS["time"]
OFFSET_ORIGINAL_INDEX = _layout.HEADER_OFFSETS["original_index"]

#: `time` value meaning "the writer cannot name this picture". Media times are >= 0, so -1 is free.
TIME_UNSET = _layout.TIME_UNSET

#: `fmt` value of the payload: three interleaved 8-bit channels - the one format a pane can blit.
FMT_RGB888 = _layout.FMT_RGB888
RGB_BYTES_PER_PIXEL = _layout.BYTES_PER_PIXEL

#: The seek request: `requested_seconds` then `generation`, the 12-byte payload of the 16-byte block.
SEEK_STRUCT = _layout.SEEK_PAYLOAD

#: The pane's announced box: `gen u32, req_w u16, req_h u16, real_w u16, real_h u16, state u8, flags u8, pad 2`.
#: The pane WRITES a request (what resolution it wants the writer to fit into) and this side ANSWERS with what it
#: really fits - a slot can be smaller than the request. Request and fact are separate states on purpose: a single
#: "make it bigger" flag cannot say "requested but not ready", and that is the state a stale picture hides in.
BOX_STRUCT = _layout.BOX
BOX_IDLE, BOX_REQUESTED, BOX_READY, BOX_FAILED = (
    _layout.BOX_IDLE, _layout.BOX_REQUESTED, _layout.BOX_READY, _layout.BOX_FAILED)
SEEK_BLOCK_SIZE = _layout.SEEK_BLOCK_SIZE
UINT32_MAX = _layout.UINT32_MAX

#: The render-status record (32 bytes, its own pid-scoped segment - see the module docstring): the seqlock
#: `generation`, the render loop's two frame counters, the ETA the backend prints, the FPS it prints, the
#: phase/engine codes a reader turns into the words the pane shows, and the reuse gate's two counters.
#: `<` keeps standard sizes and no padding; the two reserved bytes sit where they always did, so the fields
#: after them only APPENDED to the record instead of moving the ones the pane already read.
STATUS = _layout.STATUS
STATUS_SIZE = _layout.STATUS_SIZE
#: The record's fields WITHOUT `generation`: what a writer packs between its odd and even marker.
STATUS_FIELDS = _layout.STATUS_FIELDS
STATUS_FIELDS_OFFSET = _layout.STATUS_FIELDS_OFFSET

STATUS_OFFSET_GENERATION = _layout.STATUS_OFFSETS["generation"]
STATUS_OFFSET_FRAMES_RENDERED = _layout.STATUS_OFFSETS["frames_rendered"]
STATUS_OFFSET_FRAMES_TOTAL = _layout.STATUS_OFFSETS["frames_total"]
STATUS_OFFSET_ETA = _layout.STATUS_OFFSETS["eta"]
STATUS_OFFSET_FPS = _layout.STATUS_OFFSETS["fps"]
STATUS_OFFSET_PHASE = _layout.STATUS_OFFSETS["phase"]
STATUS_OFFSET_ENGINE = _layout.STATUS_OFFSETS["engine"]
STATUS_OFFSET_RESERVED = _layout.STATUS_OFFSETS["reserved"]
#: The reuse gate's counters, as the gate reports them: `processed` is how many frames it has judged (the
#: denominator), `reused` how many it served from the cached result. Zero means "no gate has judged a frame
#: yet" - the pane shows no reuse figure rather than "0 of 0".
STATUS_OFFSET_PROCESSED = _layout.STATUS_OFFSETS["processed"]
STATUS_OFFSET_REUSED = _layout.STATUS_OFFSETS["reused"]

#: `eta_seconds` meaning "the renderer cannot estimate it (yet)". A remaining time is never negative.
ETA_UNSET = _layout.ETA_UNSET

#: What the render is doing, as a byte. The pane maps a code to the word it shows (`PHASE_NAMES`).
PHASE_IDLE = _layout.PHASE_IDLE
PHASE_PREPARING = _layout.PHASE_PREPARING
PHASE_BUILDING_ENGINE = _layout.PHASE_BUILDING_ENGINE
PHASE_RENDERING = _layout.PHASE_RENDERING
PHASE_FINALISING = _layout.PHASE_FINALISING
PHASE_DONE = _layout.PHASE_DONE
PHASE_FAILED = _layout.PHASE_FAILED
PHASE_PAUSED = _layout.PHASE_PAUSED

PHASE_NAMES = {
    PHASE_IDLE: "Idle",
    PHASE_PREPARING: "Preparing",
    PHASE_BUILDING_ENGINE: "Building engine…",
    PHASE_RENDERING: "Rendering",
    PHASE_FINALISING: "Finalising",
    PHASE_DONE: "Idle",
    PHASE_FAILED: "Failed",
    PHASE_PAUSED: "Paused",
}

#: Which upscaler produced the picture, as a byte. The name is the backend's own `--backend` token.
ENGINE_UNKNOWN = _layout.ENGINE_UNKNOWN
ENGINE_PYTORCH = _layout.ENGINE_PYTORCH
ENGINE_TENSORRT = _layout.ENGINE_TENSORRT
ENGINE_NCNN = _layout.ENGINE_NCNN
ENGINE_ONNX = _layout.ENGINE_ONNX
ENGINE_DIRECTML = _layout.ENGINE_DIRECTML

ENGINE_NAMES = {
    ENGINE_UNKNOWN: "unknown",
    ENGINE_PYTORCH: "pytorch",
    ENGINE_TENSORRT: "tensorrt",
    ENGINE_NCNN: "ncnn",
    ENGINE_ONNX: "onnx",
    ENGINE_DIRECTML: "directml",
}

#: The name-to-code map is the description's: `--backend` tokens are the wire values, not a second table.
engine_code = _layout.engine_code


def status_state_id(pid: int | None = None) -> str:
    """The status block's name: one per GUI process, the same pid-scoped convention as the paused flag."""
    return _layout.STATUS_STATE_PREFIX + str(os.getpid() if pid is None else int(pid))


def _open_block(name: str, size: int):
    """Attach to a GUI-owned segment, or create it when the GUI has not got there yet.

    Returns `(segment, created)`. The user of a name is the GUI (see `utils/shm.py`); the backend only
    creates as a fallback so a render started before the window has attached still has a block, and it
    remembers that it created it so `close()` can clean up a segment nobody else will.
    """
    from .shm import attach, create

    try:
        return attach(name), False
    except FileNotFoundError:
        return create(name, size), True


def slot_bytes(width: int, height: int) -> int:
    """How many bytes one slot needs for a PAIR of `width`x`height` pictures (result then original)."""
    return PICTURES_PER_SLOT * int(width) * int(height) * RGB_BYTES_PER_PIXEL


class DisplayChannel:
    """The writer's end of the composited-frame block.

    `name` is the segment the GUI created (`/image_display<pid>` style); `box` is the pane size in
    pixels, which is what the two payload slots are sized for. With no name the channel is inert:
    `publish` answers False and the renderer never touches it.
    """

    def __init__(self, name: str | None, box=(640, 360)):
        self.name = name
        self.box = (int(box[0]), int(box[1]))
        self.created = False
        self._shm = None
        self._size_warned = False
        self._pair_warned = False
        if name:
            try:
                self._shm, self.created = _open_block(
                    name, HEADER_SIZE + 2 * slot_bytes(self.box[0], self.box[1]))
            except Exception:
                # A display that cannot be attached must never take a render down: the export is the
                # job, the pane is the courtesy.
                self._shm = None
        self.attached = self._shm is not None and len(self._shm.buf) >= HEADER_SIZE + RGB_BYTES_PER_PIXEL
        #: The bytes each slot really has (the GUI's segment is the authority, not our box).
        self.slot_size = (len(self._shm.buf) - HEADER_SIZE) // 2 if self.attached else 0

    # -- reader side of the same block (used by the pane, kept here as the layout's single source) ---
    def wanted(self) -> bool:
        """Whether the pane is asking for frames right now. False for an inert channel."""
        if not self.attached:
            return False
        return self._shm.buf[OFFSET_WANTED] != 0

    @property
    def seq(self) -> int:
        if not self.attached:
            return 0
        return HEADER.unpack_from(self._shm.buf, 0)[0]

    def fit_announced_box(self, width: int, height: int) -> tuple[int, int]:
        """The largest box with the REQUESTED aspect that this block's slot can hold.

        A pane can ask for more than the block was allocated for (it grew past the maximum the GUI chose). The honest
        answer is the size actually fitted - libplacebo's `pl_swapchain_resize` returns "what width/height the swapchain
        was actually set to", xpra clamps with `min(client, root)` and replies with the server's size. Silently writing a
        smaller payload while the pane believes otherwise is the failure mode all of them avoid.
        """
        want_w = max(2, int(width))
        want_h = max(2, int(height))
        # One PICTURE's area: a slot holds the result AND the original (PICTURES_PER_SLOT), so the box the pane can
        # have is the slot divided by both pictures. Fitting to the whole slot would produce a result that cannot be
        # paired with its own original - the two halves would have to be published apart, which is the moment-mixing
        # this layout exists to remove.
        area = (self.slot_size // (PICTURES_PER_SLOT * RGB_BYTES_PER_PIXEL)) if self.slot_size else 0
        if area <= 0 or want_w * want_h <= area:
            return want_w - (want_w & 1), want_h - (want_h & 1)
        scale = math.sqrt(area / float(want_w * want_h))
        real_w = max(2, int(want_w * scale)) & ~1
        real_h = max(2, int(want_h * scale)) & ~1
        return real_w, real_h

    def published_time(self) -> float | None:
        """The media time of the newest published picture, or None when the writer did not name it."""
        if not self.attached:
            return None
        stamp = HEADER.unpack_from(self._shm.buf, 0)[7]
        return None if stamp < 0 else float(stamp)

    def publish(self, payload, width: int, height: int, fmt: int = FMT_RGB888,
                time_s: float | None = None, seek_generation: int | None = None,
                original=None, original_index: int | None = None) -> bool:
        """Copy one composited frame into the free slot - and, when given, the original that produced it.

        `time_s` is the media time of THIS picture: the seek path knows it exactly (it decoded that frame), a
        streaming frame derives it from the export's counter (or cannot name it at all), and the header says which
        case it is instead of leaving the reader to guess.

        `seek_generation` is set by the ONE publish that answers a seek request - the renderer passes the generation
        it acted on. The pane closes a seek only on a picture that carries the generation it asked for; without it the
        only available rule was "the first named picture", which the streaming path now satisfies first.

        `original` is the SOURCE picture of this same moment (`width * height * 3` bytes as well) and
        `original_index` is its frame number in the render. Both halves go into one slot, the result first: a reader
        that does not know the flag copies the first picture and is exactly as correct as before. A block too small
        for two pictures (an older pane's block) gets the result alone and a one-time log line - the original is the
        extra, never the price of the picture.

        The payload is `width * height * 3` bytes of interleaved RGB888 (so it may be smaller than the
        slot: a box fit keeps the picture's aspect, and the header says what the payload really is).
        """
        if not self.attached:
            return False
        if not self.wanted():
            return False
        width, height = int(width), int(height)
        if fmt != FMT_RGB888 or width <= 0 or height <= 0:
            return False
        needed = width * height * RGB_BYTES_PER_PIXEL
        if needed > self.slot_size:
            # Not even one picture fits: nothing to publish, and the pane's own box is the reason.
            if not self._size_warned:
                self._size_warned = True
                from .util import log
                log(f"display: {width}x{height} RGB888 is {needed} bytes but the block's slot is "
                    f"{self.slot_size} - not publishing (the pane's box is smaller than its own frame)")
            return False
        view = memoryview(payload).cast("B")
        if len(view) != needed:
            return False
        extra = None
        index = 0
        if original is not None:
            extra = memoryview(original).cast("B")
            if len(extra) != needed:
                # The caller promised a picture of this geometry; half of it is a bug, not a degradation.
                return False
            if needed * PICTURES_PER_SLOT > self.slot_size:
                if not self._pair_warned:
                    self._pair_warned = True
                    from .util import log
                    log(f"display: the slot holds {self.slot_size} bytes - one {width}x{height} picture but not its "
                        f"original (needs {needed * PICTURES_PER_SLOT}); publishing the result alone")
                extra = None
            else:
                index = int(original_index or 0) & UINT32_MAX
        buf = self._shm.buf
        seq = HEADER.unpack_from(buf, 0)[0]
        slot = seq & 1
        start = HEADER_SIZE + slot * self.slot_size
        buf[start:start + needed] = view
        if extra is not None:
            # The result is already in place: the original follows it, in the same slot, before the header says so.
            buf[start + needed:start + 2 * needed] = extra
        # Read `wanted` again rather than reusing the check above: the pane may have gone away while the
        # payload was copied, and its byte must survive this header write untouched either way.
        wanted = buf[OFFSET_WANTED]
        stamp = TIME_UNSET if time_s is None else float(time_s)
        answers = int(seek_generation or 0) & UINT32_MAX
        flags = (DISPLAY_FLAG_SEEK_ANSWER if answers else 0) | \
                (DISPLAY_FLAG_HAS_ORIGINAL if extra is not None else 0)
        HEADER.pack_into(buf, 0, (seq + 1) & UINT32_MAX, width, height, FMT_RGB888,
                         wanted, flags, answers, stamp, index)
        return True

    def published_seek_generation(self) -> int:
        """The seek generation the newest picture answers, or 0 when it answers none."""
        if not self.attached:
            return 0
        flags = HEADER.unpack_from(self._shm.buf, 0)[5]
        if not int(flags) & DISPLAY_FLAG_SEEK_ANSWER:
            return 0
        return int(HEADER.unpack_from(self._shm.buf, 0)[6])

    def published_original_index(self) -> int | None:
        """The source frame the newest picture's original half came from, or None when the slot holds no original.

        Read beside :meth:`published_seek_generation` so the writer's own tests ask the block, not a local
        variable: the flag is the promise, and a block that says "no original" is the single-picture case.
        """
        if not self.attached:
            return None
        fields = HEADER.unpack_from(self._shm.buf, 0)
        if not int(fields[5]) & DISPLAY_FLAG_HAS_ORIGINAL:
            return None
        return int(fields[8])

    def close(self) -> None:
        """Release the block. Unlink only when this process created it (the GUI owns its own names)."""
        segment, created = self._shm, self.created
        self._shm = None
        self.attached = False
        if segment is None:
            return
        try:
            segment.close()
        except Exception:
            pass
        if created:
            try:
                segment.unlink()
            except Exception:
                pass


class DisplayBoxState:
    """The writer's side of the announced box: act on a generation change, answer with what it really fits.

    Read once per loop iteration - one 16-byte unpack at the frame boundary, where the professional sources put a
    geometry change (mpv refuses to reconfigure while a frame is displaying; libplacebo retires the old target only
    after its fences signal). Here nothing is retired, because the payload always fits a PREALLOCATED slot and each
    publication carries its own `width`/`height` in the frame header: a frame is either the old box or the new one,
    never torn.
    """

    def __init__(self, name: str | None):
        self.name = name
        self.created = False
        self._shm = None
        if name:
            try:
                self._shm, self.created = _open_block(name, BOX_STRUCT.size)
            except Exception:
                self._shm = None
        self.attached = self._shm is not None and len(self._shm.buf) >= BOX_STRUCT.size
        #: The generation acted on. None means "the first record is still a request" (the pane announces before the
        #: renderer starts, so the first iteration must apply it).
        self.last_generation = None

    def pending(self):
        """`(generation, want_w, want_h)` when the pane announced something this process has not acted on."""
        if not self.attached:
            return None
        generation, want_w, want_h, _real_w, _real_h, _state, _flags = BOX_STRUCT.unpack_from(self._shm.buf, 0)
        # The writer's own torn-read guard: a record written while this unpack ran is refused, not half-applied.
        if int(BOX_STRUCT.unpack_from(self._shm.buf, 0)[0]) != int(generation):
            return None
        generation = int(generation)
        if generation == 0 or generation == self.last_generation:
            return None
        self.last_generation = generation
        return generation, int(want_w), int(want_h)

    def answer(self, generation: int, want_w: int, want_h: int, real_w: int, real_h: int) -> None:
        """Publish what was really fitted; `state` says whether the request was honoured exactly."""
        if not self.attached:
            return
        honoured = (int(real_w), int(real_h)) == (int(want_w), int(want_h))
        BOX_STRUCT.pack_into(self._shm.buf, 0, int(generation), int(want_w), int(want_h),
                             int(real_w), int(real_h), BOX_READY if honoured else BOX_FAILED, 0)

    def close(self) -> None:
        segment, created, self._shm = self._shm, self.created, None
        self.attached = False
        if segment is None:
            return
        try:
            segment.close()
        except Exception:
            pass
        if created:
            try:
                segment.unlink()
            except Exception:
                pass


class SeekState:
    """The reader of the GUI's newest-wins seek request (16 bytes, `SEEK_STRUCT` at offset 0, seqlock at 12).

    Retired on-demand seek slot: no production renderer reads this block any more (a seek reads the output file in
    the pane). Kept as the wire-compatible legacy reader that the channel and wiring tests pin.

    The GUI writes `(seconds, generation + 1)` into one slot; the backend renders that frame once the
    generation it sees differs from the last one it acted on. One slot and no queue on purpose: a newer
    request overwrites an older one, and a render loop that never looks pays for one 12-byte read at the
    start of an iteration.

    The read is a seqlock read (`display_layout.read_seek`), the same rule the pane applies to the status
    record: an odd sequence means the GUI is inside the record, and a sequence that moved between the two
    probes means one landed while the pair was copied - either answer is `None`, never a request whose
    seconds and generation belong to different presses (`DisplayChannel.py` was the side with no guard).
    """

    def __init__(self, name: str | None):
        self.name = name
        self.created = False
        self._shm = None
        if name:
            try:
                self._shm, self.created = _open_block(name, SEEK_BLOCK_SIZE)
            except Exception:
                self._shm = None
        self.attached = self._shm is not None and len(self._shm.buf) >= SEEK_STRUCT.size
        #: The generation this process has already acted on (the value at attach is the baseline).
        self.last_generation = self.generation()

    def generation(self) -> int:
        if not self.attached:
            return 0
        record = _layout.read_seek(self._shm.buf)
        return 0 if record is None else int(record[1])

    def pending(self) -> float | None:
        """The requested time when a request newer than the last acted one is waiting, else None."""
        if not self.attached:
            return None
        record = _layout.read_seek(self._shm.buf)
        if record is None:
            return None
        seconds, generation = record
        generation = int(generation)
        if generation == self.last_generation:
            return None
        self.last_generation = generation
        return float(seconds)

    def close(self) -> None:
        segment, created = self._shm, self.created
        self._shm = None
        self.attached = False
        if segment is None:
            return
        try:
            segment.close()
        except Exception:
            pass
        if created:
            try:
                segment.unlink()
            except Exception:
                pass


class StatusChannel:
    """The writer's end of the render-status block (its own pid-scoped segment, `STATUS`).

    Frame data is the display channel's job; this block carries the numbers the pane used to scrape out
    of the backend's stdout: how far the render is, how much is left, how fast it is going, which phase
    it is in, and how many frames the reuse gate has judged and reused. It is written once per rendered
    frame and on every phase change, never instead of the log line - the log stays the record a person
    reads.

    `set()` is a partial update: the fields passed replace the stored ones and the rest are rewritten
    unchanged, so a frame tick never has to know the ETA and an ETA tick never has to know the frame
    count. The two writer threads (the render loop and the information printer) share one lock; the
    seqlock marker makes the record safe to read from the other process without one.
    """

    def __init__(self, name: str | None, engine: int = ENGINE_UNKNOWN):
        self.name = name
        self.created = False
        self._shm = None
        self._lock = threading.Lock()
        self._state = {
            "generation": 0,
            "frames_rendered": 0,
            "frames_total": 0,
            "eta_seconds": ETA_UNSET,
            "fps": 0.0,
            "phase": PHASE_IDLE,
            "engine": int(engine) & 0xFF,
            "processed": 0,
            "reused": 0,
        }
        if name:
            try:
                self._shm, self.created = _open_block(name, STATUS_SIZE)
            except Exception:
                # A status block that cannot be attached must never take a render down.
                self._shm = None
        self.attached = self._shm is not None and len(self._shm.buf) >= STATUS_SIZE
        if self.attached:
            # Continue the sequence of a block a previous writer left: the reader rejects a generation that
            # moves, so starting over at 0 under a block already at 40 would look like a torn write forever.
            self._state["generation"] = int(struct.unpack_from("<I", self._shm.buf, 0)[0]) & ~1

    def set(self, **changes) -> int:
        """Merge `changes` into the record, write it, and return the new (even) generation; 0 when detached."""
        if not self.attached or self._shm is None:
            return 0
        with self._lock:
            state = dict(self._state)
            state.update(changes)
            generation = (int(state["generation"]) + 2) & UINT32_MAX
            buf = self._shm.buf
            # Odd: a write is in progress. A reader that lands anywhere inside the record sees this and refuses.
            struct.pack_into("<I", buf, 0, (generation - 1) & UINT32_MAX)
            STATUS_FIELDS.pack_into(
                buf,
                STATUS_FIELDS_OFFSET,
                int(state["frames_rendered"]) & UINT32_MAX,
                int(state["frames_total"]) & UINT32_MAX,
                float(state["eta_seconds"]),
                float(state["fps"]),
                int(state["phase"]) & 0xFF,
                int(state["engine"]) & 0xFF,
                int(state["processed"]) & UINT32_MAX,
                int(state["reused"]) & UINT32_MAX,
            )
            # Even, written LAST: everything before this byte is already in place when a reader accepts it.
            struct.pack_into("<I", buf, 0, generation)
            state["generation"] = generation
            self._state = state
            return generation

    def close(self) -> None:
        """Release the block. Unlink only when this process created it (the GUI owns its own names)."""
        segment, created = self._shm, self.created
        self._shm = None
        self.attached = False
        if segment is None:
            return
        try:
            segment.close()
        except Exception:
            pass
        if created:
            try:
                segment.unlink()
            except Exception:
                pass


def write_seek(segment, seconds: float, generation: int) -> int:
    """Write one seek request into `segment` (a `SharedMemory` or a `SeekState`'s block); returns the generation.

    Retired production path: kept only as the legacy test-side writer paired with ``SeekState`` above.
    The GUI writes these same bytes itself, through the identical `display_layout.publish_seek`: the record is
    the payload plus the 4-byte seqlock word in the block's tail, so a writer that stopped in the middle leaves
    an odd sequence and every reader refuses the pair instead of mixing two presses.
    """
    target = getattr(segment, "_shm", None)
    if target is None:
        target = segment
    return _layout.publish_seek(target.buf, seconds, generation)
