"""Vendor the display-wire description into the pane's tree, or report whether the two copies still agree.

The wire is described once, in ``backend/src/utils/display_layout.py`` (see that file's docstring for why the
backend tree is the authoring site). The pane cannot import it - the app and the backend are two interpreters
with two independent ``src`` packages - so the pane carries a byte-identical copy, and this script is what
makes the copy:

    python3 scripts/sync_display_layout.py            # rewrite the pane's copy
    python3 scripts/sync_display_layout.py --check    # exit 1 when the copies differ (CI and the contract test)

The contract test (``tests/video/test_display_layout_contract.py``) compares the two modules field by field
as well, so a hand edit of either copy is caught even when this script is not run.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "backend" / "src" / "utils" / "display_layout.py"
TARGET = ROOT / "src" / "preview" / "transport" / "display_layout.py"


def main(argv: list[str]) -> int:
    check = "--check" in argv[1:]
    source_bytes = SOURCE.read_bytes()
    target_bytes = TARGET.read_bytes() if TARGET.exists() else b""
    if source_bytes == target_bytes:
        print(f"display_layout: the two copies agree ({len(source_bytes)} bytes)")
        return 0
    if check:
        print(
            f"display_layout: {TARGET} differs from {SOURCE} - "
            f"run `python3 scripts/sync_display_layout.py` and commit both files",
            file=sys.stderr,
        )
        return 1
    TARGET.write_bytes(source_bytes)
    print(f"display_layout: wrote {TARGET.relative_to(ROOT)} ({len(source_bytes)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
