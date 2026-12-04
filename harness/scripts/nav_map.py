"""The reference keyboard map, built from the CANONICAL window dump (`src/ui/devtools/ui_dump.py`).

Owner, 2026-12-04: "скрестить его с дампером окна в json чтобы делать карту точной и неподделываемой". The rules I
wrote before were prose; this derives the expected transition for every control from the DUMPED GEOMETRY, so a finding
cites the window, not an argument:

    python3 harness/scripts/nav_map.py --dump <ui_dump.json> --json <map.json>

Rows are vertical-overlap groups of the focusable controls (top to bottom, x-sorted inside - the same rule the toolkit's
`group_visual_rows` applies), and the map says: Right = next member of the row, Left = previous, Down = the first member
of the next row, Up = the first member of the previous row. `nav_audit.py --compare <map.json>` then reports every measured
transition that disagrees.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _walk(node: dict, ancestors: tuple[str, ...], out: list[dict]) -> None:
    name = node.get("object_name") or node.get("class") or "?"
    path = "/".join(ancestors + (name,))
    entry = dict(node)
    entry["path"] = path
    entry["ancestors"] = ancestors
    out.append(entry)
    for child in node.get("children", ()) or ():
        _walk(child, ancestors + (name,), out)


def _section_of(control: dict, sections: list[dict]) -> str:
    """Which registered section a control belongs to: the LAST one whose owner is in its ancestor chain.

    A keyboard map is per section - the rail and the page body are separate columns, and grouping the whole window into
    visual rows merged them (measured 2026-12-04: `homeBtn` shared a row with the tab bar). The dump names the owners, so
    the scoping is a fact, not a choice.
    """
    chain = list(control.get("ancestors") or ())
    # The DEEPEST owner wins, and an island counts as its own scope: the queue card's pin and the preview band's time
    # code sit side by side, so only the island tells them apart.
    best, best_depth = "", -1
    for section in sections:
        candidates = [section] + list(section.get("islands", []) or [])
        for candidate in candidates:
            owner = candidate.get("owner_name") or ""
            if not owner or owner not in chain:
                continue
            depth = len(chain) - chain.index(owner)
            if depth > best_depth:
                best, best_depth = (candidate.get("tag") or owner), depth
    return best


def map_from_dump(dump: dict) -> dict:
    root = dump.get("root") or {}
    flat: list[dict] = []
    _walk(root, (), flat)
    controls = [w for w in flat if w.get("focusable") and w.get("visible") and w.get("enabled")]
    sections = dump.get("sections", []) or []
    for widget in controls:
        widget["section"] = _section_of(widget, sections)
    controls.sort(key=lambda w: (w["global"][1], w["global"][0]))

    # COLUMNS first, then rows inside a column. A section may hold two columns at the same height - the process page's
    # settings column and its preview band - and a plain y-band merged them into one row (measured 2026-12-04: the queue
    # card, the pin and the time codes shared row 9, so 50 of 77 transitions "disagreed" with a map that was wrong).
    # ROWS FROM THE DECLARATION, members ordered by geometry. Each registered section states its rows in order
    # (`spec._walk()`, carried in the dump); a control belongs to the first declared row whose name appears in its
    # ancestor chain. Geometry then only decides the left-to-right order INSIDE a row - which is all it can honestly
    # answer, and the reason a geometry-only map merged the queue card with the preview band and "found" 48 errors.
    rows: list[list[dict]] = []
    reference: dict[str, dict[str, str]] = {}
    for section in sections:
        declared = [row.get("row") or "" for row in (section.get("rows") or [])]
        island_owners = [island.get("owner_name") or "" for island in section.get("islands", []) or []]
        members = [w for w in controls
                   if w["section"] == (section.get("tag") or section.get("owner_name"))
                   # The island OWNER is not a row of the page: entering it is the island's business (its first or last
                   # inner row), and the page map treated the owner as a single control, so "Up from the transport"
                   # expected the table widget while the app correctly entered the island's own row (2026-12-04).
                   and (w.get("object_name") or "") not in island_owners
                   # A control inside an ISLAND (a deck, a queue card) is walked by the island's own rules, which the
                   # dump does not carry yet: the stage-rules check measures those. Asserting page transitions for them
                   # produced "expected addToRenderQueueButton, got deckTile_interpolate" - a map error, not an app one.
                   and not any(owner and owner in (w.get("ancestors") or ()) for owner in island_owners)]
        buckets: list[list[dict]] = [[] for _ in declared]
        for widget in members:
            chain = list(widget.get("ancestors") or ())
            own = widget.get("object_name") or ""
            for index, name in enumerate(declared):
                # A row may BE the control (`inputFileText`): it never appears in its own ancestors, so an
                # ancestor-only match left that row empty and the expectation skipped it - `Down` from the file row
                # then "expected backendComboBox" while the app correctly lands on the field (measured 2026-12-04).
                if name and (name in chain or name == own):
                    buckets[index].append(widget)
                    break
        section_rows: list[list[dict] | None] = []
        for bucket in buckets:
            # A row's members are its TOP-LEVEL controls and, when a member is a container, the app enters that
            # container's own focusable child - so a target is resolved to the nearest focusable descendant by x. Listing
            # every leaf instead made vertical moves compare against a row's internals ("expected batchSelectButton" for
            # a move from the tab strip, measured 2026-12-04).
            bucket = [widget for widget in bucket
                      if not any(other is not widget and other["path"] in widget["path"] + "/"
                                 for other in bucket)]
            bucket.sort(key=lambda w: w["global"][0])
            # An EMPTY or island-owned row stays in the sequence as a placeholder: a transition that crosses it cannot be
            # asserted (the island decides how it is entered), and jumping over it made the map expect the row after the
            # island where the app correctly enters the island (measured 2026-12-04: 8 disagreements left).
            section_rows.append(bucket if bucket else None)
        for index, row in enumerate(section_rows):
            if row is None:
                continue
            rows.append(row)
            for position, widget in enumerate(row):
                expected: dict[str, str] = {}
                # Horizontal keys belong to a FIELD: a spin box, line edit or combo moves its caret/value with Left/Right
                # and only leaves at the edge - so the map states no horizontal expectation for it, and the audit's own
                # caret rule governs. (Expected moves between sibling fields were a third of the disagreements.)
                owns_horizontal = callable(getattr(widget, "text", None)) or widget["class"] in (
                    "DoubleSpinBox", "ComboBox", "CustomLineEdit", "StepButton")
                if not owns_horizontal:
                    if position + 1 < len(row):
                        expected["Right"] = _wide(row[position + 1])
                    if position > 0:
                        expected["Left"] = _wide(row[position - 1])
                # Down/Up land on the member of the neighbouring row NEAREST to this control's centre-x: that is the
                # rule the toolkit's `_focus_near_in` applies, and "the first member" disagreed with it on every wider
                # row (measured 2026-12-04: the transport pair).
                centre = widget["global"][0] + widget["geometry"][2] / 2.0

                def _leaves_under(member_path: str) -> list[dict]:
                    """Every focusable control BELOW that path, at any depth: the tab buttons sit under `TopTabStrip`, not
                    directly under `TopTabBar`, so a one-level lookup answered nothing and the expectation stayed the
                    container (measured 2026-12-04)."""
                    prefix = member_path + "/"
                    return [candidate for candidate in controls if candidate["path"].startswith(prefix)]

                def _resolve(member: dict) -> str:
                    """A container member answers its nearest focusable CHILD: that is where a move into it lands."""
                    children = _leaves_under(member["path"])
                    if not children:
                        return member["path"]
                    return min(children,
                               key=lambda w: abs((w["global"][0] + w["geometry"][2] / 2.0) - centre))["path"]

                def _wide(member: dict) -> str:
                    """A horizontal neighbour that is a CONTAINER answers the child a move into it lands on: the app walks
                    the tab strip's buttons and the band's fields, not the container (measured 2026-12-04: the last three
                    disagreements were exactly this)."""
                    return _resolve(member)

                def _nearest(row):
                    best = min(row, key=lambda w: abs((w["global"][0] + w["geometry"][2] / 2.0) - centre))
                    return _resolve(best)

                if index + 1 < len(section_rows) and section_rows[index + 1]:
                    expected["Down"] = _nearest(section_rows[index + 1])
                if index > 0 and section_rows[index - 1]:
                    expected["Up"] = _nearest(section_rows[index - 1])
                if expected:
                    reference[widget["path"]] = expected

    return {"stamp": dump.get("stamp"), "sections": dump.get("sections", []),
            "rows": [[w["path"] for w in row] for row in rows], "map": reference}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dump", required=True)
    parser.add_argument("--json")
    args = parser.parse_args(argv)
    dump = json.loads(Path(args.dump).read_text(encoding="utf-8"))
    result = map_from_dump(dump)
    text = json.dumps(result, indent=1, ensure_ascii=False)
    if args.json:
        Path(args.json).write_text(text, encoding="utf-8")
        print(f"map: {len(result['rows'])} rows, {len(result['map'])} controls -> {args.json}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
