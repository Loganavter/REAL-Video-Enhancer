"""A headless dump of the live widget tree: geometry, size policy, font, palette, text.

RVE had no in-app answer to "what is that rectangle": the inspector shows one widget at a time and a screenshot shows
pixels without names. The sibling app ships a Dump widget / Dump window pair in its inspector and this is RVE's analogue
(owner, 2026-12-02: "добавь в меню инспектора дампы аналогично blinktable"), minus the parts RVE does not have (there is
no action registry here, so no action binding per node).

Shape, and why each field is there:

* ``geometry`` is ``QWidget.geometry()`` - PARENT-local for children, screen-relative for a top-level. The root states
  ``geometry_space`` so a reader never mistakes a child's offset for a screen position.
* ``size_hint`` / ``minimum_size_hint`` / ``policy``: the numbers a layout argues with - the answer to "why is this row
  clipped" is usually that the hint exceeds the box.
* ``font``: family, pixel size, bold - the face that actually resolved, which is what a mono/proportional question needs
  (`QFont.family()` is the REQUEST, so the resolved family comes from `QFontInfo`).
* ``palette``: window/text/base hex plus alpha - the colour half of "what is this painted like".
* ``text``: read through a ``text()`` callable when the widget has one (labels, buttons, line edits), clipped, never a
  ``getattr`` that could trigger side effects.

Best-effort per field: a widget that raises on any read contributes the rest, because a dump that dies on one exotic
widget is useless exactly when it is needed.
"""

from __future__ import annotations

import json
import tempfile
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QPoint
from PySide6.QtGui import QFontInfo
from PySide6.QtWidgets import QWidget

#: Geometry coordinate space declared on the dump root. TWO fields, two spaces, and the difference is the point:
#: `geometry` is parent-local (what Qt lays out with), `global` is the widget's top-left on the SCREEN - where the control
#: actually is in the user's window, window placement included. A keyboard map needs the second (measured 2026-12-04:
#: TopTabBar geometry [0, 0, 500, 34] against global [109, 35]).
GEOMETRY_SPACE = "geometry: parent-local; global: screen coordinates (window placement included)"

#: How much of a widget's text the dump keeps - enough to identify it, never enough to paste a document in.
TEXT_LIMIT = 300


def _hex(color) -> str:
    """``#rrggbb`` or ``#rrggbb@<alpha>`` - the same convention the sibling app's dump uses."""
    try:
        name = color.name()
    except Exception:
        return ""
    try:
        alpha = int(color.alpha())
    except Exception:
        return name
    return name if alpha >= 255 else f"{name}@{alpha}"


def _read_text(widget: QWidget) -> str:
    read = getattr(widget, "text", None)
    if not callable(read):
        return ""
    try:
        value = read()
    except Exception:
        return ""
    if not isinstance(value, str):
        return ""
    return value if len(value) <= TEXT_LIMIT else value[:TEXT_LIMIT] + "\u2026"


def _font_of(widget: QWidget) -> dict:
    font = widget.font()
    try:
        resolved = QFontInfo(font).family()
    except Exception:
        resolved = ""
    return {"family": resolved, "requested": font.family(), "pixel_size": font.pixelSize(),
            "point_size": round(font.pointSizeF(), 2), "bold": font.bold(), "italic": font.italic()}


#: palette role -> the Qt enum member it names (the enum's members are Window/Text/... - not upper-case lookups).
_PALETTE_ROLES = (("window", "Window"), ("text", "Text"), ("base", "Base"),
                  ("button", "Button"), ("highlight", "Highlight"))


def _palette_of(widget: QWidget) -> dict:
    from PySide6.QtGui import QPalette

    try:
        palette = widget.palette()
    except Exception:
        return {}
    out = {}
    for name, member in _PALETTE_ROLES:
        try:
            out[name] = _hex(palette.color(getattr(QPalette.ColorRole, member)))
        except Exception:
            continue
    return out


def _accepts_focus(widget: QWidget) -> bool:
    """Does the keyboard reach this widget at all? The toolkit's own predicate, not a second opinion."""
    from sli_ui_toolkit.ui.managers.nav_rows import accepts_keyboard_focus

    try:
        return bool(accepts_keyboard_focus(widget))
    except Exception:
        return False


def _policy_of(widget: QWidget) -> dict:
    try:
        policy = widget.sizePolicy()
        return {"horizontal": str(policy.horizontalPolicy()).rsplit(".", 1)[-1],
                "vertical": str(policy.verticalPolicy()).rsplit(".", 1)[-1]}
    except Exception:
        return {}


def node(widget: QWidget, *, depth: int = 0) -> dict:
    """One widget and its children, as plain data. `depth` is kept only so a truncated tree can say where it stopped."""
    geometry = widget.geometry()
    origin = widget.mapToGlobal(QPoint(0, 0))
    out = {
        "class": type(widget).__name__,
        "object_name": widget.objectName(),
        "geometry": [geometry.x(), geometry.y(), geometry.width(), geometry.height()],
        # GLOBAL rect and focus policy: a keyboard map cannot be built from parent-local geometry, and "is this control
        # reachable by arrows at all" is the focus policy. Both were the two facts the dump lacked (2026-12-04).
        "global": [origin.x(), origin.y()],
        "focus_policy": int(widget.focusPolicy()),
        "focusable": bool(_accepts_focus(widget)),
        "visible": widget.isVisible(),
        "enabled": widget.isEnabled(),
        "size_hint": [widget.sizeHint().width(), widget.sizeHint().height()],
        "minimum_size_hint": [widget.minimumSizeHint().width(), widget.minimumSizeHint().height()],
        "policy": _policy_of(widget),
        "font": _font_of(widget),
        "palette": _palette_of(widget),
    }
    text = _read_text(widget)
    if text:
        out["text"] = text
    tooltip = widget.toolTip()
    if tooltip:
        out["tooltip"] = tooltip[:TEXT_LIMIT]
    children = widget.children()
    kids = [child for child in children if isinstance(child, QWidget)]
    if kids:
        out["children"] = [node(child, depth=depth + 1) for child in kids]
    return out


def dump_widget_tree(root: QWidget | None) -> dict:
    """The dump for `root` (None answers a dump that says so instead of raising)."""
    if root is None:
        return {"stamp": _stamp(), "error": "no widget to dump", "geometry_space": GEOMETRY_SPACE}
    return {
        "stamp": _stamp(),
        "geometry_space": GEOMETRY_SPACE,
        "app": "REAL-Video-Enhancer",
        "root": node(root),
        # The navigation manager's own sections, by owner class and tag. A keyboard map is PER SECTION (the rail and the
        # page body are separate columns; grouping the whole window into visual rows merged them - measured 2026-12-04),
        # so the dump has to say which section a control belongs to. Only facts are recorded: the owner's class and the
        # tag the app registered it under.
        "sections": _sections(),
    }


def _sections() -> list[dict]:
    """What the navigation manager registered right now: tag, section class, owner class."""
    try:
        from sli_ui_toolkit.managers import NavigationManager

        out = []
        for owner, spec in NavigationManager.get_instance()._sections:
            entry = {"tag": getattr(spec, "_tag", ""), "section": type(spec).__name__,
                     "owner": type(owner).__name__, "owner_name": owner.objectName()}
            # NESTED sections, by the owner of each island: a deck's open stage, a queue card's table. Without them a
            # keyboard map cannot tell the queue card's pin from the preview band beside it - they sit in one column at
            # one height (measured 2026-12-04: the map asserted 50 transitions the page never had).
            islands = []
            try:
                for _row, sub in spec._walk():
                    island_owner = getattr(sub, "_owner", None)
                    if island_owner is not None:
                        islands.append({"tag": getattr(sub, "_tag", ""), "owner_name": island_owner.objectName(),
                                        "owner": type(island_owner).__name__})
            except Exception:
                islands = []
            entry["islands"] = islands
            # The section's DECLARED rows, in its own order: the walk is the app's statement of what a row is, and a
            # geometry-only map cannot recover it (the queue card and the preview band share one container and one
            # height - measured 2026-12-04: 48 of 75 'disagreements' were the map merging two declared rows).
            declared = []
            try:
                for row, sub in spec._walk():
                    if row is None:
                        continue
                    declared.append({"row": row.objectName() or type(row).__name__,
                                     "island": (getattr(sub, "_owner", None).objectName()
                                                if getattr(sub, "_owner", None) is not None else None)})
            except Exception:
                declared = []
            entry["rows"] = declared
            out.append(entry)
        return out
    except Exception:
        return []


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def write_dump(root: QWidget | None, *, prefix: str = "rve_ui_dump", directory: Path | None = None) -> Path:
    """Write the dump next to the temp dir and answer its path: `<prefix>_<Class>_<stamp>.json`."""
    name = type(root).__name__ if root is not None else "none"
    folder = Path(directory) if directory is not None else Path(tempfile.gettempdir())
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{prefix}_{name}_{_stamp()}.json"
    path.write_text(json.dumps(dump_widget_tree(root), indent=2, ensure_ascii=False), encoding="utf-8")
    return path
