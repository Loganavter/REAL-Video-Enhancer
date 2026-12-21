"""Out-of-process H.273 planar-to-RGB24 conversion, run by a free-threaded Python 3.15 interpreter.

Why this file exists: `frames._planar_rgb24` is the one CPU-heavy pure-Python conversion on the preview path
(1440x1080 10-bit: ~17 ms idle, ~40 ms inside the app, ~381 ms behind a busy Python thread). PySide6 still ships
GIL-only (abi3) wheels, so the Qt application cannot run on a free-threaded interpreter - but this one function
can, in a helper process that converts with the very same `frames._planar_rgb24` code (no second implementation,
no second colour table) and shares the pictures through POSIX shared memory: the planarity goes in already packed,
the RGB24 comes out where `FrameRef` can wrap it (a pipe copy of 9.3 MB a frame cost ~15 ms; a shm window ~2 ms).

Wire format (control over stdin/stdout, pictures over the two shared-memory blocks the header names):
  request : u32 header_len | JSON header {"w","h","format","layout":[hsub,vsub,depth,shift],
                                         "color_space","color_range","in","out"}
            the three tightly packed planes (Y, Cb, Cr) are already in the "in" block, back to back
  response: u32 header_len | JSON header {"ok": true, "bytes": N, "ms": worker_ms} (or {"ok": false, "error": ...})
            the RGB24 picture is in the "out" block (N = W*H*3)
  on startup, before any request: the same framing with {"ready": true, "gil": ...}
"""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
import time
from multiprocessing import shared_memory


def _load_frames():
    """Load `frames.py` by path: it imports nothing but the standard library and numpy (lazily)."""
    from pathlib import Path

    path = Path(__file__).with_name("frames.py")
    spec = importlib.util.spec_from_file_location("rve_preview_frames", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["rve_preview_frames"] = module
    spec.loader.exec_module(module)
    return module


class _Frame:
    """The duck-typed decoded frame `_planar_rgb24` reads: sizes and three tightly packed plane views."""

    __slots__ = ("width", "height", "planes")

    def __init__(self, width: int, height: int, planes) -> None:
        self.width = int(width)
        self.height = int(height)
        self.planes = planes


def _read_exact(stream, count: int):
    if count <= 0:
        return b""
    chunks = []
    remaining = int(count)
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _write_message(stream, header: dict) -> None:
    raw = json.dumps(header).encode("utf-8")
    stream.write(struct.pack("<I", len(raw)))
    stream.write(raw)
    stream.flush()


def _plane_byte_offsets(width, height, layout):
    hsub, vsub, depth, _shift = layout
    sample_bytes = 2 if int(depth) > 8 else 1
    cw = (width + int(hsub) - 1) // int(hsub)
    ch = (height + int(vsub) - 1) // int(vsub)
    return (width * height * sample_bytes, cw * ch * sample_bytes, cw * ch * sample_bytes)


def main() -> int:
    out = sys.stdout.buffer
    inp = sys.stdin.buffer
    try:
        frames = _load_frames()
        import numpy  # noqa: F401  - fail here, before the handshake, when numpy is missing
    except Exception as exc:  # the client falls back to the in-process conversion on EOF
        sys.stderr.write(f"rgb_worker: cannot start: {exc}\n")
        return 2
    _write_message(out, {"ready": True, "gil": bool(getattr(sys, "_is_gil_enabled", lambda: True)())})
    blocks: dict[str, object] = {}
    while True:
        head = _read_exact(inp, 4)
        if head is None:
            break
        (length,) = struct.unpack("<I", head)
        raw = _read_exact(inp, length)
        if raw is None:
            break
        try:
            meta = json.loads(raw.decode("utf-8"))
            width = int(meta["w"])
            height = int(meta["h"])
            format_name = str(meta["format"])
            layout = tuple(int(value) for value in meta["layout"])
            name_in = str(meta["in"])
            name_out = str(meta["out"])
            blocks = {key: block for key, block in blocks.items() if key in (name_in, name_out)}
            for name in (name_in, name_out):
                if name not in blocks:
                    blocks[name] = shared_memory.SharedMemory(name=name, create=False)
            src = blocks[name_in]
            dst = blocks[name_out]
            sizes = _plane_byte_offsets(width, height, layout)
            cuts = (0, sizes[0], sizes[0] + sizes[1], sum(sizes))
            views = [memoryview(src.buf)[cuts[i]:cuts[i + 1]] for i in range(3)]
            frame = _Frame(width, height, views)
            started = time.perf_counter()
            rgb = frames._planar_rgb24(frame, format_name, layout, meta.get("color_space"), meta.get("color_range"))
            ms = (time.perf_counter() - started) * 1000.0
            if len(rgb) > len(dst.buf):
                raise ValueError(f"out block too small: {len(dst.buf)} < {len(rgb)}")
            memoryview(dst.buf)[:len(rgb)] = rgb
            _write_message(out, {"ok": True, "bytes": len(rgb), "ms": round(ms, 2)})
        except Exception as exc:
            _write_message(out, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    for block in blocks.values():
        try:
            block.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
