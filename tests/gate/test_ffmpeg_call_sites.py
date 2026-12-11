"""No partisan ffmpeg/ffprobe: every caller is on the list, and the list may only shrink.

The source-facts plan (2026-12-09) found the same file described by several processes, and a third opinion
about a file is where a lie is born: a second probe nobody re-reads, a regex path that disagrees with the
parser, a `duration x fps` beside the container's own count. This test does not judge what a caller does -
it makes a NEW one a review decision instead of an accident.

Two kinds of entry are legitimate and both are named in the baseline with the reason:
  * the PROBE - one read of the source, behind `rve-backend.py --print_video_info`;
  * the WRITER / DECODER - the pipe that renders, and the seek reader that moves inside a file.

Ratchet: the baseline is `file<TAB>count`, a new file always fails, and a listed file that grows a call fails
too. Regenerating the baseline down is a cleanup; regenerating it up is the review this test exists to force.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "harness" / "ffmpeg-call-sites.txt"

#: Every path whose code may spawn a process. A file outside these roots is not scanned at all.
ROOTS = ("src", "backend/src")
SCANNED_FILES = ("REAL-Video-Enhancer.py",)

#: A process spawn, in the spellings this repo uses.
SPAWN = re.compile(r"\b(subprocess\.(?:run|Popen|call|check_output|check_call)|Popen)\s*\(")
#: The tool as a literal, or through the app's own path variable (`ffmpeg_path`, `FFMPEG_PATH`).
TOOL = re.compile(r"ffmpeg|ffprobe", re.IGNORECASE)


def _sources() -> list[Path]:
    files: list[Path] = []
    for root in ROOTS:
        files.extend(sorted((ROOT / root).rglob("*.py")))
    files.extend(ROOT / name for name in SCANNED_FILES)
    return [p for p in files if "__pycache__" not in p.parts]


def scan() -> dict[str, int]:
    """`relative path -> how many spawn sites in it name ffmpeg or ffprobe`."""
    found: dict[str, int] = {}
    for path in _sources():
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if not TOOL.search(text):
            continue
        count = len(SPAWN.findall(text))
        if count:
            # `as_posix`: the baseline file spells every entry with `/`, and it is an allow-list of FILES, not of
            # one host's separators (`str(Path)` would spell them `\` on Windows).
            found[path.relative_to(ROOT).as_posix()] = count
    return found


def load_baseline() -> dict[str, int]:
    baseline: dict[str, int] = {}
    if not BASELINE.is_file():
        return baseline
    for line in BASELINE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, count = line.partition("\t")
        baseline[name.strip()] = int(count or 0)
    return baseline


def test_no_call_site_outside_the_baseline() -> None:
    baseline = load_baseline()
    assert baseline, (
        f"{BASELINE.relative_to(ROOT)} is missing or empty - the allow-list is the point of this test; "
        "regenerate it with `python3 -m pytest tests/test_ffmpeg_call_sites.py --regen`"
    )
    found = scan()

    new = sorted(set(found) - set(baseline))
    assert not new, (
        "a file that is not on the allowed list spawns ffmpeg/ffprobe: "
        + ", ".join(new)
        + " - read the source through the probe (`rve-backend.py --print_video_info`) or add the file to "
          "harness/ffmpeg-call-sites.txt WITH the reason in the review, not silently"
    )

    grown = {name: (baseline[name], count) for name, count in found.items() if count > baseline.get(name, 0)}
    assert not grown, (
        "an allowed caller grew a new spawn site: "
        + ", ".join(f"{name} {old}->{new_count}" for name, (old, new_count) in sorted(grown.items()))
    )


def test_the_baseline_can_only_shrink() -> None:
    """A listed file that now has fewer sites must be lowered, so the ratchet keeps biting."""
    baseline = load_baseline()
    if not baseline:
        return
    found = scan()
    improved = {name: (baseline[name], found.get(name, 0))
                for name in baseline if found.get(name, 0) < baseline[name]}
    assert not improved, (
        "the tree improved and the baseline still records the old counts - lower them in "
        "harness/ffmpeg-call-sites.txt: "
        + ", ".join(f"{name} {old}->{new}" for name, (old, new) in sorted(improved.items()))
    )
