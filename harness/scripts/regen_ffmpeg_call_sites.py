#!/usr/bin/env python3
"""Rewrite `harness/ffmpeg-call-sites.txt` from the tree.

The baseline may only go DOWN. This script exists so a cleanup can record itself in one command; running it
after ADDING a caller is the review that `test_ffmpeg_call_sites.py` exists to force, and it should say why
in the commit that does it.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from harness.tests.test_ffmpeg_call_sites import BASELINE, load_baseline, scan  # noqa: E402

HEADER = (
    "# Files that may spawn ffmpeg/ffprobe, and how many spawn sites each has.\n"
    "# Ratchet: a new file fails, a grown count fails, a lowered count must be recorded here.\n"
    "# The two legitimate kinds: the PROBE (one read of the source) and the WRITER/DECODER (the pipe).\n"
    "# Regenerate DOWN with: python3 harness/scripts/regen_ffmpeg_call_sites.py\n"
)


def main() -> int:
    previous = load_baseline()
    found = scan()
    grown = {name: (previous[name], count) for name, count in found.items()
             if name in previous and count > previous[name]}
    new = sorted(set(found) - set(previous))
    for name, (old, new_count) in sorted(grown.items()):
        print(f"GROWN {name}: {old} -> {new_count}")
    for name in new:
        print(f"NEW   {name}: {found[name]}")
    if grown or new:
        print("\nThis is the review the gate exists to force: say in the commit why each one is legitimate.")
    lines = [HEADER.rstrip("\n")]
    lines += [f"{name}\t{count}" for name, count in sorted(found.items())]
    BASELINE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {BASELINE.relative_to(ROOT)}: {len(found)} file(s), {sum(found.values())} site(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
