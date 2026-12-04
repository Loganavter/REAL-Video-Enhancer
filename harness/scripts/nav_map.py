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
    chain = control.get("ancestors") or ()
    for section in sections:
        owner = section.get("owner_name") or ""
        if owner and owner in chain:
            return section.get("tag") or owner
    return ""


def map_from_dump(dump: dict) -> dict:
    root = dump.get("root") or {}
    flat: list[dict] = []
    _walk(root, (), flat)
    controls = [w for w in flat if w.get("focusable") and w.get("visible") and w.get("enabled")]
    sections = dump.get("sections", []) or []
    for widget in controls:
        widget["section"] = _section_of(widget, sections)
    controls.sort(key=lambda w: (w["global"][1], w["global"][0]))

    # CENTRE-Y bands with the toolkit's own tolerance (half the median height, floored at 4 px): overlap grouping
    # merged the whole page into one row as soon as a tall scroll container was present (measured 2026-12-04: 27
    # controls in one row). The rule is `sli_ui_toolkit.ui.managers.nav_rows.group_visual_rows`, mirrored here because
    # the map is built from the dump's data, not from live widgets.
    heights = sorted(widget["geometry"][3] for widget in controls)
    tolerance = max(4.0, (heights[len(heights) // 2] if heights else 0) / 2.0)
    rows: list[list[dict]] = []
    ordered = []
    for tag in {w["section"] for w in controls}:
        ordered.extend(sorted((w for w in controls if w["section"] == tag),
                              key=lambda w: (w["global"][1], w["global"][0])))
    for widget in ordered:
        centre = widget["global"][1] + widget["geometry"][3] / 2.0
        if rows:
            first = rows[-1][0]
            first_centre = first["global"][1] + first["geometry"][3] / 2.0
            if abs(centre - first_centre) <= tolerance:
                rows[-1].append(widget)
                continue
        rows.append([widget])
    for row in rows:
        row.sort(key=lambda w: w["global"][0])

    reference: dict[str, dict[str, list[str]]] = {}
    for index, row in enumerate(rows):
        for position, widget in enumerate(row):
            expected = {}
            if position + 1 < len(row):
                expected["Right"] = row[position + 1]["path"]
            if position > 0:
                expected["Left"] = row[position - 1]["path"]
            if index + 1 < len(rows):
                expected["Down"] = rows[index + 1][0]["path"]
            if index > 0:
                expected["Up"] = rows[index - 1][0]["path"]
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
