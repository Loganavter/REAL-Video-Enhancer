"""Does a 1920x1080 frame reach the pane through the forced seek path?

Red-before for `rve-display-seek-publish-1080p-2026-12-02`: during a 1080p export the pane never holds the start still,
and the backend's seek line reads `publish=0.0ms` - i.e. `RenderVideo._publish_display(force=True)` returned False
before `channel.publish`.

The two early exits on that path that can depend on the frame's SIZE are

    stager.submit(frame, w, h, time_s=...)            -> False
    previous = stager.take(force=True)                -> None

so this probe runs the stager alone, at both sizes, with a real torch tensor (no Qt, no renderer), and prints which one
answers False and what `DisplayStager` said about the box. A 160x120 frame must publish (the working sibling) and a
1920x1080 frame is the suspect: the probe judges the INSTRUMENT itself that way - a size that already works is the
control, and a zero for the control means the harness is wrong rather than the app.

Usage (one GPU job at a time; hold the GPU lock):
    flock -n /var/tmp/opencode/gpu.lock python3 harness/scripts/probe_display_seek_1080p.py
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for entry in (str(ROOT), str(ROOT / "backend")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _frame(torch, height: int, width: int):
    """A Frame-shaped object: the stager reads `_tensor` (NCHW float) and nothing else that needs a decoder."""
    import types

    tensor = torch.zeros((1, 3, height, width), dtype=torch.float32)
    return types.SimpleNamespace(_tensor=tensor, width=width, height=height)


def _probe(height: int, width: int, box: tuple[int, int], torch) -> dict:
    from backend.src.utils.DisplayStager import DisplayStager

    stager = DisplayStager(box[0], box[1])
    frame = _frame(torch, height, width)
    submitted = stager.submit(frame, width, height, time_s=0.0)
    taken = stager.take(force=True) if submitted else None
    picture = None
    if taken is not None:
        try:
            payload = taken[0]
            picture = (len(payload), taken[2], taken[3], taken[4])
        except Exception:
            picture = ("unexpected", type(taken).__name__)
    return {"size": f"{width}x{height}", "box": f"{box[0]}x{box[1]}", "submit": submitted,
            "take": taken is not None, "picture": picture}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--box", default="2000x1400", help="the pane's announced box (default: the live 1080p run)")
    parser.add_argument("--labelled", default="160x120,1920x1080", help="frames to probe, smallest first (the control first)")
    args = parser.parse_args()
    box = tuple(int(part) for part in args.box.lower().split("x"))
    try:
        import torch
    except Exception as error:                      # pragma: no cover - the probe needs the app's venv
        print(f"torch unavailable ({error}); run this with the app's interpreter")
        return 2
    # The stager resolves torch through the backend's own Frame module (`frame_module._torch`), which is None until the
    # renderer's import path fills it. Without this line `submit` answers False for EVERY size and the probe blames the
    # app for its own missing wiring - the control exists to catch exactly that.
    from backend.src.utils import frame as frame_module

    if frame_module._torch is None:
        frame_module._torch = torch

    rows = []
    for item in args.labelled.split(","):
        height, width = (int(part) for part in item.lower().split("x"))
        rows.append(_probe(height, width, box, torch))
    control = rows[0]
    print(f"box={control['box']}")
    for row in rows:
        print(f"  {row['size']:>10s}  submit={row['submit']!s:5s} take={row['take']!s:5s} picture={row['picture']}")
    if not control["submit"] or not control["take"]:
        print("INSTRUMENT FAILED: the control frame did not publish - fix the probe before judging 1080p")
        return 3
    bad = [row for row in rows[1:] if not (row["submit"] and row["take"])]
    print("VERDICT:", "a large frame fails the forced path: " + ", ".join(r["size"] for r in bad) if bad
          else "both sizes publish - the 1080p fault is NOT in the stager")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
