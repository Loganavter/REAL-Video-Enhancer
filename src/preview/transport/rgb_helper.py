"""The preview's planar-to-RGB24 conversion, offloaded to a free-threaded Python 3.15 helper process.

`frames._planar_rgb24` costs ~17 ms per 1440x1080 frame on a GIL build and ~40 ms inside the running app, where the
GUI thread holds the GIL in its Qt calls (measured 2026-12-21: 18 ms idle, 381 ms behind a busy Python thread, 40 ms
in-app). On CPython 3.15.2 free-threaded the same conversion is 8 ms idle AND 8 ms behind a busy Python thread. PySide6
still ships GIL-only (abi3) wheels - the Qt application cannot run on a free-threaded interpreter yet - so the one
hot function runs in a helper process on a free-threaded interpreter instead, and the Qt process stays on its GIL
build.

The pictures travel through two shared-memory blocks (a pipe copy of 9.3 MB a frame cost ~15 ms; a shm window
~2 ms): the caller copies the three plane views into `io`, the worker converts with the SAME code (`frames.py`,
loaded from this folder) and writes the RGB24 bytes into `out`, and the caller wraps them into the `FrameRef`'s
bytes. A missing, dead or slow helper answers None and the caller converts in-process as before - the picture never
depends on the helper being there.

Enable/disable: `RVE_RGB_HELPER=0` disables; `RVE_RGB_HELPER_PYTHON` names the interpreter to run the worker with.
The default candidates are the user-local 3.15t venv this branch set up and a `python3.15t` on PATH.
"""

from __future__ import annotations

import atexit
import json
import os
import select
import shutil
import struct
import subprocess
import threading
from multiprocessing import shared_memory
from pathlib import Path

from ...runtime.runner import frozen_child_environment

__all__ = ["converted", "reset"]

#: One helper per process, one request in flight (a lock serializes concurrent decoders: the compare's and a queue
#: item's). A helper that dies, times out or answers an error is disabled for the rest of the process.
_LOCK = threading.Lock()
_STATE: dict = {"proc": None, "giving_up": False, "error": None, "io": None, "out": None,
                "calls": 0, "total_ms": 0.0}
_HANDSHAKE_TIMEOUT_S = 8.0
_FRAME_TIMEOUT_S = 3.0
_DEFAULT_PYTHON = "~/.local/share/rve/py315t-venv/bin/python"


def _enabled() -> bool:
    return str(os.environ.get("RVE_RGB_HELPER", "1")).strip().lower() not in ("0", "false", "no", "off")


def _candidates():
    named = os.environ.get("RVE_RGB_HELPER_PYTHON")
    if named:
        yield os.path.expanduser(named)
    yield os.path.expanduser(_DEFAULT_PYTHON)
    for name in ("python3.15t", "python3.15"):
        found = shutil.which(name)
        if found:
            yield found


def _worker_path() -> str:
    return str(Path(__file__).with_name("rgb_worker.py"))


def _log(message: str) -> None:
    try:
        from ..diagnostics import log

        log(message)
    except Exception:
        pass


def _write_all(stream, data) -> None:
    view = memoryview(data)
    while view.nbytes:
        written = stream.write(view)
        if written is None:
            return
        if written <= 0:
            raise BrokenPipeError("helper pipe closed while writing")
        view = view[written:]


def _read_exact(stream, count: int) -> bytes:
    chunks = []
    remaining = int(count)
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("helper pipe closed while reading")
        chunks.append(chunk)
        remaining -= len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _read_message(proc, timeout: float):
    """One framed header from the helper, or None when nothing arrived within `timeout`.

    POSIX uses `poll`, not `select`: a grown process (the full test suite) has descriptors above
    FD_SETSIZE, and `select` fails with "filedescriptor out of range" for a pipe on such a descriptor.
    On platforms without `poll` (Windows) a reader thread provides the timeout around a blocking read.
    """
    stream = proc.stdout
    if hasattr(select, "poll"):
        poller = select.poll()
        poller.register(stream.fileno(), select.POLLIN)
        if not poller.poll(max(0, int(timeout * 1000))):
            return None
        (length,) = struct.unpack("<I", _read_exact(stream, 4))
        return json.loads(_read_exact(stream, length).decode("utf-8"))
    result = []
    failure = []

    def _reader() -> None:
        try:
            (length,) = struct.unpack("<I", _read_exact(stream, 4))
            result.append(json.loads(_read_exact(stream, length).decode("utf-8")))
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller thread
            failure.append(exc)

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()
    reader.join(timeout)
    if reader.is_alive():
        return None
    if failure:
        raise failure[0]
    return result[0] if result else None


def _release_blocks() -> None:
    for key in ("io", "out"):
        block = _STATE.get(key)
        _STATE[key] = None
        if block is None:
            continue
        try:
            block.close()
            block.unlink()
        except Exception:
            pass


def _new_block(size: int):
    """A private shared-memory window, not registered with the resource tracker (we unlink it ourselves)."""
    try:
        return shared_memory.SharedMemory(create=True, size=size, track=False)
    except TypeError:          # older Python without `track=`
        return shared_memory.SharedMemory(create=True, size=size)


def _blocks(need_in: int, need_out: int):
    """The two shared-memory windows, (re)created when either is too small for this picture."""
    io_block = _STATE.get("io")
    out_block = _STATE.get("out")
    if io_block is None or io_block.size < need_in:
        if io_block is not None:
            try:
                io_block.close()
                io_block.unlink()
            except Exception:
                pass
        _STATE["io"] = _new_block(max(1, int(need_in)))
        io_block = _STATE["io"]
    if out_block is None or out_block.size < need_out:
        if out_block is not None:
            try:
                out_block.close()
                out_block.unlink()
            except Exception:
                pass
        _STATE["out"] = _new_block(max(1, int(need_out)))
        out_block = _STATE["out"]
    return io_block, out_block


def _stop() -> None:
    proc = _STATE.get("proc")
    _STATE["proc"] = None
    if proc is not None:
        try:
            if proc.poll() is None:
                proc.stdin.close()
                proc.terminate()
                proc.wait(timeout=1.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    _release_blocks()


def _give_up(reason: str) -> None:
    if not _STATE.get("giving_up"):
        _STATE["giving_up"] = True
        _STATE["error"] = str(reason)
        _log(f"rgb helper: off, converting in-process ({reason})")
    _stop()


def _start():
    if _STATE.get("giving_up") or _STATE["proc"] is not None:
        return _STATE["proc"]
    if not _enabled():
        _STATE["giving_up"] = True
        _STATE["error"] = "disabled by RVE_RGB_HELPER"
        return None
    worker = _worker_path()
    if not os.path.exists(worker):
        _give_up("no worker script")
        return None
    reasons = []
    for candidate in _candidates():
        if not candidate or not os.path.exists(candidate):
            continue
        try:
            proc = subprocess.Popen([candidate, worker], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, bufsize=0,
                                    env=frozen_child_environment())
        except Exception as exc:
            reasons.append(f"{candidate}: {exc}")
            continue
        try:
            meta = _read_message(proc, _HANDSHAKE_TIMEOUT_S)
            if meta and meta.get("ready"):
                _STATE["proc"] = proc
                atexit.register(_stop)
                _log(f"rgb helper: {candidate} (gil={meta.get('gil')})")
                return proc
            reasons.append(f"{candidate}: no ready handshake")
        except Exception as exc:
            reasons.append(f"{candidate}: {exc}")
        try:
            proc.kill()
            proc.wait(timeout=1.0)
        except Exception:
            pass
    _give_up("; ".join(reasons) or "no free-threaded interpreter found")
    return None


def reset() -> None:
    """Drop the helper state (tests only): the next conversion starts a fresh process."""
    with _LOCK:
        _stop()
        _STATE["giving_up"] = False
        _STATE["error"] = None
        _STATE["calls"] = 0
        _STATE["total_ms"] = 0.0


def _plane_views(frame, layout):
    """The three tightly packed plane views of `frame`, or None when it does not carry PyAV-style planes."""
    hsub, vsub, depth, _shift = layout
    planes = getattr(frame, "planes", None)
    if planes is None:
        return None
    selected = list(planes)[:3]
    if len(selected) < 3:
        return None
    width, height = int(frame.width), int(frame.height)
    hsub, vsub = int(hsub), int(vsub)
    sample_bytes = 2 if int(depth) > 8 else 1
    sizes = ((width, height),
             ((width + hsub - 1) // hsub, (height + vsub - 1) // vsub),
             ((width + hsub - 1) // hsub, (height + vsub - 1) // vsub))
    views = []
    for plane, (plane_w, plane_h) in zip(selected, sizes):
        view = memoryview(plane)
        row_bytes = plane_w * sample_bytes
        stride = int(getattr(plane, "line_size", row_bytes) or row_bytes)
        if stride == row_bytes or len(view) < stride * plane_h:
            views.append(view[:row_bytes * plane_h])
        else:
            # Padded rows (swscale output): repack tightly; rare on PyAV's own planes.
            views.append(memoryview(b"".join(
                view[row * stride:row * stride + row_bytes] for row in range(plane_h))))
    return views


def converted(frame, format_name: str, layout, color_space, color_range) -> bytes | None:
    """RGB24 bytes for one planar `frame` from the free-threaded helper, or None to convert in-process."""
    if _STATE.get("giving_up"):
        return None
    views = _plane_views(frame, layout)
    if views is None:
        return None
    width, height = int(frame.width), int(frame.height)
    need_in = sum(view.nbytes for view in views)
    need_out = width * height * 3
    with _LOCK:
        proc = _start()
        if proc is None:
            return None
        try:
            io_block, out_block = _blocks(need_in, need_out)
            io_view = memoryview(io_block.buf)
            offset = 0
            for view in views:
                io_view[offset:offset + view.nbytes] = view
                offset += view.nbytes
            header = json.dumps({
                "w": width,
                "h": height,
                "format": str(format_name),
                "layout": [int(value) for value in layout],
                "color_space": color_space,
                "color_range": color_range,
                "in": io_block.name,
                "out": out_block.name,
            }).encode("utf-8")
            _write_all(proc.stdin, struct.pack("<I", len(header)))
            _write_all(proc.stdin, header)
            meta = _read_message(proc, _FRAME_TIMEOUT_S)
        except Exception as exc:
            _give_up(f"{type(exc).__name__}: {exc}")
            return None
        if not meta or not meta.get("ok"):
            _give_up(f"worker error: {None if not meta else meta.get('error')}")
            return None
        if int(meta.get("bytes") or 0) != need_out:
            _give_up("worker returned a wrong-sized picture")
            return None
        try:
            payload = bytes(memoryview(out_block.buf)[:need_out])
        except Exception as exc:
            _give_up(f"{type(exc).__name__}: {exc}")
            return None
        _STATE["calls"] += 1
        _STATE["total_ms"] += float(meta.get("ms") or 0.0)
        if _STATE["calls"] % 1000 == 0:
            _log(f"rgb helper: {_STATE['calls']} frames, worker ms avg {_STATE['total_ms'] / _STATE['calls']:.1f}")
        return payload
