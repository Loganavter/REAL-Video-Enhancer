"""The display wire, described once: the records, offsets, widths and byte values both processes must share.

The app and the backend are two interpreters with two independent ``src`` packages - the backend is started
with its own interpreter and its own tree (``backend/rve-backend.py:6-7,209``; ``src/constants.py:106,116-119``),
and ``build.py`` ships it as a directory. No module is importable by both, so the wire is **not** described by
an import in either direction: it is described here, as ordered field tables from which every struct, size and
offset below is computed, and each tree carries its own copy of this file (the pane's copy is
``src/preview/transport/display_layout.py``).

**This file is the one authoring site.** It lives beside the writer because the backend is the side that packs
the header and therefore the side that owns its field order (``projects/rve/docs/dev/recon/previewer-decision-2026-12-11/
boundary.md`` §E.4). The pane's copy is produced by ``scripts/sync_display_layout.py`` and must stay
byte-identical: ``tests/video/test_display_layout_contract.py`` compares the two copies field by field, packs
values with one and unpacks them with the other, and fails the moment either copy's field order or width
changes. Before this file neither side had such a check - each test suite pinned only its own literals, so a
field added to one copy was invisible to the other until a frame read garbage.

**Why field tables and not literal format strings.** A field at the wrong offset does not raise: it draws a
torn or colour-shifted picture, reports a frame counter as a phase byte, or hands the renderer the wrong
second. A table names every field once, in order, with its ``struct`` code; ``HEADER``, ``HEADER_OFFSETS`` and
the rest are derived from it, so no offset or width is ever typed twice. The ``struct`` module ignores the
spaces the literals used to carry, which is why the derived formats compare equal on every byte they describe.

**The seek request is a seqlock.** ``/seek_state<pid>`` used to be a bare ``<dI`` payload: the GUI wrote
seconds and generation, the renderer read them, and nothing could tell a complete pair from one caught
half-written (boundary.md §B). A torn read pairs new seconds with the old generation (the press lands and
nothing moves) or old seconds with the new generation (the renderer acts on a moment nobody asked for). The
block now carries the same seqlock the render-status record uses (`StatusChannel.set`): `sequence` is written
ODD before the payload and the next EVEN value LAST, and a reader accepts only an even sequence that did not
move between its two probes - the rule `DisplayReader.status` applies to the status record. The guard rides
in the block's 4 trailing bytes, so `seconds` and `generation` keep the offsets and widths they always had,
and a block written by an older producer (whose tail is still zero, i.e. an even sequence) is read as a
complete request instead of being refused.
"""

from __future__ import annotations

import struct

#: One field of a record: the name both sides call it, its ``struct`` code, and how many of that code.
#: ``x`` is a pad - it reserves bytes and round-trips no value, exactly like ``2x`` in the struct language.
Field = tuple[str, str, int]


def _format(fields: tuple[Field, ...]) -> str:
    """The ``struct`` format of an ordered field table: little-endian, standard sizes, no implicit padding."""
    return "<" + "".join(code * count for _name, code, count in fields)


def _offsets(fields: tuple[Field, ...]) -> dict[str, int]:
    """Every field's byte offset, accumulated from the table - the only place an offset is computed."""
    offsets: dict[str, int] = {}
    position = 0
    for name, code, count in fields:
        offsets[name] = position
        position += struct.calcsize("<" + code * count)
    return offsets


# --- the display header ---------------------------------------------------------------------------
# The frame header plus the two payload slots: the pane allocates it, the renderer publishes into it. Its
# offsets are a pixel contract - the slots start at ``HEADER_SIZE``, so growing a field moves every picture.

#: 27 bytes: sequence, the picture's size and format, the viewer's request byte, the pair/seek flags, the
#: answered seek generation, the picture's media time and the original half's source frame.
HEADER_FIELDS: tuple[Field, ...] = (
    ("seq", "I", 1),
    ("width", "H", 1),
    ("height", "H", 1),
    ("fmt", "B", 1),
    ("wanted", "B", 1),
    ("flags", "B", 1),
    ("reserved", "I", 1),
    ("time", "d", 1),
    ("original_index", "I", 1),
)
HEADER = struct.Struct(_format(HEADER_FIELDS))
HEADER_SIZE = HEADER.size
HEADER_OFFSETS = _offsets(HEADER_FIELDS)

#: `flags` bit 0: the newest picture ANSWERS a seek request, and `reserved` holds that request's generation.
#: It exists because "the first picture with a media time" stopped meaning "the seek's answer" the day the
#: streaming path began naming every frame it draws (measured 2026-11-24: a press at 1.888 s displayed 4.046 s).
FLAG_SEEK_ANSWER = 0x01
#: `flags` bit 1: the slot ALSO holds the original picture after the result, and `original_index` names its
#: source frame. One publication carries both halves of a compare, so they cannot come from different moments;
#: the result stays FIRST, so a reader that does not know this bit copies the first picture and draws what it
#: drew before.
FLAG_HAS_ORIGINAL = 0x02
#: `time` value the writer packs when it cannot name the picture. Media times are >= 0, so -1 is free.
TIME_UNSET = -1.0
#: `fmt` value of the payload: three interleaved 8-bit channels - the one format a pane can blit.
FMT_RGB888 = 1
BYTES_PER_PIXEL = 3
#: How many pictures one slot holds when the pair flag is set: the result, then the original.
PICTURES_PER_SLOT = 2

# --- the announced box ----------------------------------------------------------------------------
# The pane WRITES a request (the box it wants the writer to fit into) and the renderer ANSWERS with what it
# really fits. Request and fact are separate states on purpose: a single "make it bigger" flag cannot say
# "requested but not ready", and that is the state a stale picture hides in.

#: 16 bytes: the generation the pane bumps per announcement, the requested box, the fitted box, a state byte
#: and a reserved byte. The pane's `DisplayBoxWriter.announce` and the renderer's `DisplayBoxState` both read
#: the same record, and both bracket it with two generation probes.
BOX_FIELDS: tuple[Field, ...] = (
    ("generation", "I", 1),
    ("req_w", "H", 1),
    ("req_h", "H", 1),
    ("real_w", "H", 1),
    ("real_h", "H", 1),
    ("state", "B", 1),
    ("flags", "B", 1),
    ("pad", "x", 2),
)
BOX = struct.Struct(_format(BOX_FIELDS))
BOX_SIZE = BOX.size
BOX_OFFSETS = _offsets(BOX_FIELDS)
BOX_IDLE, BOX_REQUESTED, BOX_READY, BOX_FAILED = 0, 1, 2, 3

# --- the render status ----------------------------------------------------------------------------
# Its own pid-scoped segment, never appended to the frame header: a counter record does not deserve the
# header's pixel blast radius. Written from two threads (the render loop and the writer thread on encoder
# failure), read by the pane; the seqlock is what makes that safe without a lock across processes.

#: 32 bytes: the seqlock generation, the two frame counters, the ETA and FPS, the phase and engine codes, a
#: reserved pair, and the reuse gate's two counters.
STATUS_RECORD_FIELDS: tuple[Field, ...] = (
    ("generation", "I", 1),
    ("frames_rendered", "I", 1),
    ("frames_total", "I", 1),
    ("eta", "f", 1),
    ("fps", "f", 1),
    ("phase", "B", 1),
    ("engine", "B", 1),
    ("reserved", "2x", 1),
    ("processed", "I", 1),
    ("reused", "I", 1),
)
STATUS = struct.Struct(_format(STATUS_RECORD_FIELDS))
STATUS_SIZE = STATUS.size
STATUS_OFFSETS = _offsets(STATUS_RECORD_FIELDS)
#: The record's fields WITHOUT `generation`: what `StatusChannel.set` packs between its odd and even marker.
STATUS_FIELDS = struct.Struct(_format(STATUS_RECORD_FIELDS[1:]))
STATUS_FIELDS_OFFSET = STATUS_OFFSETS["frames_rendered"]

#: `eta_seconds` meaning "the renderer cannot estimate it (yet)". A remaining time is never negative.
ETA_UNSET = -1.0

#: What the render is doing, as a byte. The pane's `PHASE_NAMES` maps a code to the word it shows; the two
#: tables are compared by `tests/video/test_status_slot.py`.
PHASE_IDLE = 0
PHASE_PREPARING = 1
PHASE_BUILDING_ENGINE = 2
PHASE_RENDERING = 3
PHASE_FINALISING = 4
PHASE_DONE = 5
PHASE_FAILED = 6
PHASE_PAUSED = 7

#: Which upscaler produced the picture, as a byte. The name is the backend's own `--backend` token.
ENGINE_UNKNOWN = 0
ENGINE_PYTORCH = 1
ENGINE_TENSORRT = 2
ENGINE_NCNN = 3
ENGINE_ONNX = 4
ENGINE_DIRECTML = 5

# --- the newest-wins seek request -----------------------------------------------------------------
# 16 bytes, one slot: the GUI writes `(seconds, generation + 1)` and the renderer renders that frame once the
# generation differs from the last one it acted on. A newer request overwrites an older one - there is no
# queue - so the block must never be read as a pair half from one request and half from the previous one.

#: `requested_seconds` (double) + `generation` (uint32) = the 12-byte payload both sides always knew.
SEEK_PAYLOAD_FIELDS: tuple[Field, ...] = (("seconds", "d", 1), ("generation", "I", 1))
SEEK_PAYLOAD = struct.Struct(_format(SEEK_PAYLOAD_FIELDS))
#: The payload plus the seqlock word in the block's 4 trailing bytes.
SEEK_RECORD_FIELDS: tuple[Field, ...] = SEEK_PAYLOAD_FIELDS + (("sequence", "I", 1),)
SEEK_RECORD = struct.Struct(_format(SEEK_RECORD_FIELDS))
SEEK_BLOCK_SIZE = SEEK_RECORD.size
SEEK_OFFSETS = _offsets(SEEK_RECORD_FIELDS)
SEEK_SEQUENCE_OFFSET = SEEK_OFFSETS["sequence"]
SEEK_SEQUENCE = struct.Struct("<I")

UINT32_MAX = 0xFFFFFFFF

# --- the block names ------------------------------------------------------------------------------
# Every name is pid-scoped to the GUI process, which creates the blocks; the backend only ever attaches.

DISPLAY_STATE_PREFIX = "/image_display"
SEEK_STATE_PREFIX = "/seek_state"
STATUS_STATE_PREFIX = "/status_state"
DISPLAY_BOX_PREFIX = "/display_box"


_ENGINE_CODES = {
    "pytorch": ENGINE_PYTORCH,
    "tensorrt": ENGINE_TENSORRT,
    "ncnn": ENGINE_NCNN,
    "onnx": ENGINE_ONNX,
    "directml": ENGINE_DIRECTML,
}


def engine_code(backend: object) -> int:
    """The `engine` byte for a backend name (`--backend`/`self.backend`); unknown names stay `ENGINE_UNKNOWN`."""
    return _ENGINE_CODES.get(str(backend or "").strip().lower(), ENGINE_UNKNOWN)


def publish_seek(buf, seconds: float, generation: int) -> int:
    """Write one seek request as a sealed record: odd marker, payload, the next even marker LAST.

    `buf` is the GUI-owned 16-byte block. The sequence continues from whatever is there, forced even first: a
    block whose previous writer died between its markers left an odd value, and continuing from it would keep
    the record looking half-written forever. Returns the generation written, so the caller can log the request
    number it actually sent.
    """
    current = int(SEEK_SEQUENCE.unpack_from(buf, SEEK_SEQUENCE_OFFSET)[0]) & ~1
    sequence = (current + 2) & UINT32_MAX
    SEEK_SEQUENCE.pack_into(buf, SEEK_SEQUENCE_OFFSET, (sequence - 1) & UINT32_MAX)
    generation = int(generation) & UINT32_MAX
    SEEK_PAYLOAD.pack_into(buf, 0, float(seconds), generation)
    SEEK_SEQUENCE.pack_into(buf, SEEK_SEQUENCE_OFFSET, sequence)
    return generation


def read_seek(buf) -> tuple[float, int] | None:
    """`(seconds, generation)` when `buf` holds a complete request, `None` when it is caught mid-write.

    The two probes `DisplayReader.status` makes on the status record: an odd sequence means a write is in
    flight, and a sequence that moved between the probes means one landed while the payload was being copied.
    Either way the pair is refused rather than paired with the wrong generation. Four attempts cost almost
    nothing (the writer's critical section is two `pack_into` calls) and let a completed record be seen on
    this tick instead of the next.
    """
    for _ in range(4):
        before = int(SEEK_SEQUENCE.unpack_from(buf, SEEK_SEQUENCE_OFFSET)[0])
        if before & 1:
            continue
        seconds, generation = SEEK_PAYLOAD.unpack_from(buf, 0)
        after = int(SEEK_SEQUENCE.unpack_from(buf, SEEK_SEQUENCE_OFFSET)[0])
        if after != before:
            continue
        return float(seconds), int(generation)
    return None
