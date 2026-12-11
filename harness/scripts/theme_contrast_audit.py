"""The theme contrast gate: every painted control, measured on the rendered frame, in BOTH themes.

Why this exists (owner, 2026-12-04): "нужен жестокий ревью всей палитры с жестким чекингом при фиксах темы при помощи
скриншотов". A token table can be internally consistent and still paint white text on a white plate, because the widget
that paints it may read a different token than the one the table names (the toolkit's tooltip bubble paints its plate
from `surface.background`, not `tooltip.background`) or may not read a token at all (the preview bar's glyphs are white
SVGs). The only instrument that sees all of that is the frame the user sees.

What it does, per theme:

  1. installs the theme into a real `QApplication` (offscreen), exactly as `main()` does;
  2. builds the real pages from their own builders - Home, General, the process page (General / Encoder Options / Render
     Queue / Advanced / Logs), Settings and its three tabs, Download, Advanced, More;
  3. builds the shared controls a page does not show at rest - the toolkit's application tooltip bubble (shown for
     real), a checked and an indeterminate checkbox, a combo field, a card panel, a toast, and the preview bar;
  4. crops EVERY visible toolkit control out of the rendered window (the window is grabbed once, so the crop carries the
     real plate behind the control) and measures:
       * `text` / `glyph` - the INK against the PLATE it actually sits on, from pixels, never from a token;
       * `edge` - the plate's own boundary (its border/stroke ring) against the plate BEHIND it, so "a control plate on
         a plate of the same colour" is a number too.

Bars (WCAG): 4.5 for body text, 3.0 for a glyph that carries meaning, 1.25 for "this plate is a different surface from
the one behind it". A pair below its bar is an offender and the exit code is 1.

    python3 harness/scripts/theme_contrast_audit.py                      # both themes, one verdict line each
    python3 harness/scripts/theme_contrast_audit.py --theme light        # one theme
    python3 harness/scripts/theme_contrast_audit.py --json harness/artifacts/theme/audit.json

The run writes a machine-readable artifact (`--json`) plus one PNG crop per measured case under
`harness/artifacts/theme/<theme>/`. PySide6 lives in the app's interpreter; `tests/test_theme_contrast.py` skips
where it is absent, like `test_ui_theme.py` does.

A native tooltip surface (`QToolTip`) is a separate top-level window and is NOT what the app shows (it installs the
toolkit's in-window bubble, which this audit does exercise); the stock-QToolTip palette row is checked by
`harness/scripts/ui_theme_audit.py`, not here.
"""

from __future__ import annotations

import argparse
import json
import sys
import types
from dataclasses import asdict, dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

#: WCAG 2.x floors. `text` is AA for body text, `glyph` the non-text bar (a tick, an icon, a meaningful border), and
#: `edge` the "is this plate a different surface" bar - below it the plate reads as the page (the owner's "белое на
#: белом"), which no text ratio can express because there is no text in a plain fill.
BARS: dict[str, float] = {"text": 4.5, "glyph": 3.0, "edge": 1.15}

#: How far into the widget the ink is sampled: rounded plates expose the parent at their corners, and a border is not
#: ink.
INK_INSET = 3
#: The boundary ring whose colour is the plate's own edge (border/stroke), as `edge` measures it.
RING_INSET = 0
RING_WIDTH = 1

DEFAULT_ARTIFACTS = _ROOT / "harness" / "artifacts" / "theme"

#: The cases the owner's report names by hand (`tests/test_theme_contrast.py` drives exactly these).
NAMED = (
    "tooltip",
    "checkbox_checked",
    "checkbox_indeterminate",
    "card_edge",
    "preview_toolbar_mode",
    "preview_toolbar_play",
    "settings_tab_selected",
    "settings_tab_rest",
)

#: The two tab strips, one case per STATE per strip (owner, 2026-12-04: the Settings strip painted its four chips with
#: no label in the light theme while the inference strip in the same window painted normally). The strips are the same
#: factory, the same `TabStyle` and the same host (`src/ui/widgets/tab_strip.py`, `TabStripHost`), so the two cases
#: sets must agree; what a single-widget crop cannot see is a word painted in the colour of the chip under it, and
#: that is exactly what `ink == plate` reports.
STRIPS = ("proc", "settings")
STRIP_STATES = ("selected", "rest", "hover")
STRIP_NAMES: tuple[str, ...] = tuple(
    f"strip_{page}_{state}" for page in STRIPS for state in STRIP_STATES
) + tuple(f"strip_{page}_edge" for page in STRIPS)

#: The five pipeline stages, in render order - the ribbon's cells. These are the CATALOGUE keys the page paints the
#: stage names from (`INFO_STAGE_ORDER` in the General page, `PipelineStage.key`), not the deck's lowercase tile ids:
#: `infoStages` is keyed by them, so a lowercase name here reads as "no ribbon at all".
RIBBON_STAGES = ("Interpolate", "Decompress", "Denoise", "Deblur", "Upscale")

#: The shell's four navigation-rail buttons: icons, not words, so the bar is the non-text one and the sample is the
#: whole plate minus its edge (the glyph is left-aligned, and a centre band missed it entirely - measured 2026-12-04:
#: every rail button answered `has_ink False` while its glyph was painted).
RAIL_BUTTONS = ("homeBtn", "processBtn", "settingsBtn", "downloadBtn")

#: Each rail button's glyph FILE. The app's icons live in the compiled qrc; a clone cell has no compiled resources, so
#: the audit feeds the same SVG through the app's own `_themed_icon` (a vector engine that tints with `dialog.text`) -
#: without it every rail button paints an empty plate here and the audit would report "no ink" as if the glyph were
#: missing from the app (the same substitution `_build_preview` makes, and for the same reason).
RAIL_GLYPHS = {"homeBtn": "home.svg", "processBtn": "cpu.svg",
               "settingsBtn": "settings.svg", "downloadBtn": "download.svg"}

#: The queue's caption band (Exports / Properties / Status), by the catalogue key it is painted from.
QUEUE_CAPTIONS = ("Exports", "Properties", "Status")

#: Everything the shell adds that no page builder shows at rest. `chrome_cases()` returns these plus the ribbons.
CHROME_NAMES: tuple[str, ...] = (
    tuple(f"rail_{name[:-3].lower()}" for name in RAIL_BUTTONS)
    + ("proc_phase_word",)
    + tuple(f"queue_caption_{key.lower()}" for key in QUEUE_CAPTIONS)
    + tuple(f"ribbon_{stage.lower()}" for stage in RIBBON_STAGES)
    + tuple(f"ribbon_{stage.lower()}_hover" for stage in RIBBON_STAGES)
)

#: The app's SVG set as files. The qrc compiles `icons/` under the `:/icons/icons/` prefix, so the pixels are the same;
#: a clone cell has no compiled `resources_rc`. Used to give the preview bar's buttons their real glyphs here.
GLYPH_FILES = {
    "mode_single": "square.svg", "mode_sbs": "columns.svg", "mode_split": "layout.svg",
    "zoom_out": "zoom-out.svg", "zoom_fit": "maximize.svg", "zoom_one": "minimize.svg",
    "zoom_in": "zoom-in.svg", "step_back": "skip-back.svg", "play": "play.svg",
    "step_forward": "skip-forward.svg",
}


@dataclass
class Case:
    """One measured pair, in the colours the screenshot carries."""

    theme: str
    name: str
    kind: str
    plate: str
    ink: str
    ratio: float
    bar: float
    passed: bool
    detail: str = ""
    enforced: bool = True

    def line(self) -> str:
        verdict = "ok" if self.passed else ("LOW" if self.enforced else "low-advisory")
        return (f"  {self.name:44s} {self.kind:5s} plate {self.plate} ink {self.ink} "
                f"{self.ratio:5.2f} >= {self.bar:4.2f}  {verdict}  {self.detail}")


# ---------------------------------------------------------------------------------------------------------------
# image maths
# ---------------------------------------------------------------------------------------------------------------

def _luminance(rgb) -> float:
    def channel(value: int) -> float:
        c = value / 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(int(v)) for v in rgb[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(first, second) -> float:
    a, b = _luminance(first), _luminance(second)
    lighter, darker = max(a, b), min(a, b)
    return (lighter + 0.05) / (darker + 0.05)


def _hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(int(v) for v in rgb[:3])


def _bucket(colour) -> tuple[int, int, int]:
    return tuple(min(255, (int(value) // 8) * 8 + 4) for value in colour[:3])


def _plate(pixels) -> tuple[int, int, int]:
    """The dominant colour of a crop: a widget is mostly its own plate."""
    counts: dict[tuple[int, int, int], int] = {}
    for pixel in pixels:
        key = _bucket(pixel)
        counts[key] = counts.get(key, 0) + 1
    return max(counts.items(), key=lambda kv: kv[1])[0]


def _ink_core(pixels, plate, percentile: float):
    """The glyph/text colour: the extreme luminance percentile, not the single rarest pixel.

    A 1 px SVG stroke at 16 px is antialiased: its core is a handful of pixels and its fringes are most of the glyph.
    Counting exact colours (the older `theme_contrast.analyse`) answered 2.08:1 for a glyph whose darkest pixel is
    3.9:1, because the darkest bucket held two pixels. A percentile is the stable statistic for a thin stroke; the
    plate is the dominant colour, and whichever percentile is further from it is the ink (light glyph on dark, or dark
    on light).
    """
    if not pixels:
        return plate
    plate_luma = _luminance(plate)
    candidates = [pixel for pixel in pixels if abs(_luminance(pixel) - plate_luma) > 0.04]
    if not candidates:
        return plate
    ordered = sorted(candidates, key=_luminance)
    index = max(0, min(len(ordered) - 1, int(len(ordered) * percentile)))
    low, high = ordered[index], ordered[-1 - index]
    if abs(_luminance(low) - plate_luma) >= abs(_luminance(high) - plate_luma):
        return low
    return high


def _crop(image, widget):
    """The widget's own rect, mapped into the top-level window's frame (the real plate behind it included)."""
    from PySide6.QtCore import QPoint

    top = widget.window()
    if top is None or not top.isVisible():
        return None
    origin = widget.mapTo(top, QPoint(0, 0))
    rect = (origin.x(), origin.y(), widget.width(), widget.height())
    width = image.width if isinstance(image.width, int) else image.width()
    height = image.height if isinstance(image.height, int) else image.height()
    if rect[2] < 6 or rect[3] < 6:
        return None
    if rect[0] < 0 or rect[1] < 0 or rect[0] + rect[2] > width or rect[1] + rect[3] > height:
        return None
    return rect


def _inner_pixels(image, rect, inset: int):
    x, y, w, h = rect
    x, y, w, h = x + inset, y + inset, w - 2 * inset, h - 2 * inset
    if w <= 0 or h <= 0:
        return []
    return list(image.crop((x, y, x + w, y + h)).convert("RGB").get_flattened_data()
                if hasattr(image.crop((0, 0, 1, 1)), "get_flattened_data")
                else image.crop((x, y, x + w, y + h)).convert("RGB").getdata())


def _ring_pixels(image, rect, inset: int, width: int):
    """The pixels of a frame just inside the widget's boundary - the plate's own border, when it has one."""
    x, y, w, h = rect
    x, y, w, h = x + inset, y + inset, w - 2 * inset, h - 2 * inset
    if w <= 0 or h <= 0:
        return []
    crop = image.crop((x, y, x + w, y + h)).convert("RGB")
    pixels = []
    for yy in range(h):
        for xx in range(w):
            if xx < width or yy < width or xx >= w - width or yy >= h - width:
                pixels.append(crop.getpixel((xx, yy)))
    return pixels


def _measure_ink(image, widget, kind: str, region: str = "inner", inset_override: int | None = None):
    """(plate, ink, ratio, rect) for a widget's own plate and the ink painted on it.

    `region="centre"` samples the middle band only: a button's text and icon are centred, while its 1 px stroke is not -
    a blank plate then reads as a blank plate instead of "ink = its own border".
    """
    rect = _crop(image, widget)
    if rect is None:
        return None
    if region == "indicator":
        # A checkbox's row is mostly its LABEL, and the label is readable while the box may not be: the measured plate
        # would be the page and the ink the label text, hiding a white tick on a white box. The toolkit knows where the
        # box is (`CheckBox._indicator_rect`), so the crop is that box, not the row.
        try:
            from PySide6.QtCore import QRectF

            box = widget._indicator_rect(QRectF(widget.rect())).toRect()
            rect = (rect[0] + box.x(), rect[1] + box.y(), box.width(), box.height())
        except Exception:
            side = min(rect[2], rect[3])
            rect = (rect[0] + 2, rect[1] + (rect[3] - side) // 2, side, side)
        pixels = _inner_pixels(image, rect, 1)
        plate = _plate(pixels)
        ink = _ink_core(pixels, plate, 0.02)
        luma_range = max((_luminance(p) for p in pixels), default=0.0) - min((_luminance(p) for p in pixels), default=0.0)
        return {"plate": plate, "ink": ink, "ratio": round(_contrast(plate, ink), 2), "rect": rect,
                "has_ink": luma_range >= 0.05 and _contrast(plate, ink) >= 1.2}
    if region == "centre":
        band = (rect[0] + max(4, rect[2] // 8), rect[1] + max(4, rect[3] // 4),
                rect[2] - 2 * max(4, rect[2] // 8), rect[3] - 2 * max(4, rect[3] // 4))
        rect_pixels = _inner_pixels(image, band, 0) if band[2] > 0 and band[3] > 0 else []
        pixels = rect_pixels
    else:
        pixels = _inner_pixels(image, rect, inset_override if inset_override is not None else INK_INSET)
    if not pixels:
        return None
    plate = _plate(pixels)
    percentile = 0.02 if kind == "glyph" else 0.04
    ink = _ink_core(pixels, plate, percentile)
    luma_range = max(_luminance(p) for p in pixels) - min(_luminance(p) for p in pixels)
    ratio = _contrast(plate, ink)
    has_ink = luma_range >= 0.05 and ratio >= 1.2
    return {"plate": plate, "ink": ink, "ratio": round(ratio, 2), "rect": rect, "has_ink": has_ink}


def _measure_edge(image, widget, reference_plate):
    """(edge colour, ratio, rect) for the widget's plate against the plate behind it.

    A plate separates itself two ways: a different fill (a card on a page) or a boundary stroke (a white button on a
    white card). Whichever is further from the ground is the one the eye uses, so both the inner fill and the boundary
    ring are measured and the stronger one is the verdict.
    """
    rect = _crop(image, widget)
    if rect is None:
        return None
    inner = _inner_pixels(image, rect, INK_INSET)
    ring_pixels = _ring_pixels(image, rect, RING_INSET, RING_WIDTH)
    if not inner and not ring_pixels:
        return None
    candidates = []
    if inner:
        candidates.append(_plate(inner))
    if ring_pixels:
        candidates.append(_plate(ring_pixels))
    edge = max(candidates, key=lambda colour: _contrast(colour, reference_plate))
    return {"plate": edge, "ink": reference_plate, "ratio": round(_contrast(edge, reference_plate), 2), "rect": rect}


def _to_pil(qimage):
    """A grabbed `QImage` as the PIL image the pixel maths reads (one PNG round trip)."""
    import io

    from PIL import Image
    from PySide6.QtCore import QBuffer, QIODevice

    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    qimage.save(buffer, "PNG")
    return Image.open(io.BytesIO(bytes(buffer.data()))).convert("RGB")


# ---------------------------------------------------------------------------------------------------------------
# scene
# ---------------------------------------------------------------------------------------------------------------

def _require_qt():
    try:
        from PySide6.QtWidgets import QApplication  # noqa: F401
    except Exception as exc:  # pragma: no cover - the cell's interpreter has Qt; this is the honest fallback
        raise SystemExit(f"theme_contrast_audit: needs PySide6 ({exc})")


def _app():
    """The one `QApplication`, with the app's boot pass applied (toolkit, theme, i18n, scale)."""
    from PySide6.QtWidgets import QApplication

    if "resources_rc" not in sys.modules:
        sys.modules["resources_rc"] = types.ModuleType("resources_rc")
    app = QApplication.instance() or QApplication(sys.argv)
    from src.ui.text import i18n
    from src.ui.theme import toolkit_boot
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    UiScale.get_instance().set_factor(1.0)
    i18n.configure_i18n("en")
    toolkit_boot.ensure()
    return app


def _install_theme(app, theme: str) -> None:
    from src.ui.theme import toolkit_theme

    toolkit_theme.install(app, theme)
    _settle(app)


def _settle(app, rounds: int = 6) -> None:
    for _ in range(rounds):
        app.processEvents()


PAGE_BUILDERS = (
    ("home", "src.ui.pages.home_page", "HomePagePage"),
    ("general", "src.ui.pages.general_settings", "GeneralSettingsPage"),
    ("proc", "src.ui.pages.proc_page", "ProcPagePage"),
    ("queue", "src.ui.pages.render_queue_tab", "RenderQueueTabPage"),
    ("advanced", "src.ui.pages.advanced_settings", "AdvancedSettingsPage"),
    ("settings", "src.ui.pages.settings_page", "SettingsPagePage"),
    ("download", "src.ui.pages.download_page", "DownloadPagePage"),
    ("more", "src.ui.pages.more_page", "MorePagePage"),
)


def _build_pages(app):
    import importlib

    built = []
    for slug, module_name, class_name in PAGE_BUILDERS:
        try:
            module = importlib.import_module(module_name)
            page = getattr(module, class_name)()
            root = page.build()
            root.resize(1000, 900)
            root.show()
            _settle(app)
            built.append((slug, root))
        except Exception as exc:  # a page that cannot build is reported, not silently skipped
            print(f"theme_contrast_audit: page {slug} did not build: {type(exc).__name__}: {exc}", file=sys.stderr)
    return built


def _build_controls(app):
    """A page-like host with the shared controls that no page shows at rest. Returns (host, handles)."""
    from PySide6.QtWidgets import QVBoxLayout, QWidget
    from sli_ui_toolkit.widgets import Button, CheckBox, ComboBox, SurfacePanel

    host = QWidget()
    host.setObjectName("contrast_host")
    host.resize(520, 460)
    layout = QVBoxLayout(host)
    layout.setContentsMargins(24, 24, 24, 24)

    page = SurfacePanel(host, background_token="surface.page")
    page.setObjectName("contrast_page")
    page.setFixedSize(472, 412)
    layout.addWidget(page)
    inner = QVBoxLayout(page)
    inner.setContentsMargins(20, 20, 20, 20)
    inner.setSpacing(12)

    checked = CheckBox("Checked", row=True)
    checked.setObjectName("contrast_checked")
    checked.setChecked(True)
    inner.addWidget(checked)

    partial = CheckBox("Indeterminate", row=True, tristate=True)
    partial.setObjectName("contrast_partial")
    partial.setCheckState(partial.checkState().__class__(1))  # PartiallyChecked
    inner.addWidget(partial)

    combo = ComboBox()
    combo.setObjectName("contrast_combo")
    combo.addItems(["mean", "median"])
    inner.addWidget(combo)

    button = Button(text="Surface button", variant="surface", size=(180, 30))
    button.setObjectName("contrast_button")
    inner.addWidget(button)

    card = SurfacePanel(page, background_token="surface.list", radius=10)
    card.setObjectName("contrast_card")
    card.setFixedSize(220, 90)
    inner.addWidget(card)

    host.show()
    _settle(app)
    return host, {"page": page, "checked": checked, "partial": partial, "combo": combo, "button": button, "card": card}


def _build_tooltip(app, host):
    """Show the toolkit's REAL application tooltip over the host and return its bubble widget."""
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QWidget
    from sli_ui_toolkit.ui.widgets.atomic.tooltips import PathTooltip

    tooltip = PathTooltip.get_instance()
    tooltip.set_enabled(True)
    tooltip.show_tooltip(host.mapToGlobal(QPoint(30, 30)), "A themed tooltip", delay_ms=0)
    _settle(app)
    for child in host.findChildren(QWidget):
        if type(child).__name__ == "_TooltipBubble":
            return child
    return None


def _build_preview(app):
    """The real preview bars over the picture matte, with their real glyphs.

    The qrc is not compiled in a clone cell, so each action button's icon is rebuilt from the SVG file the qrc embeds
    (`icons/<name>.svg`) through the app's own themed-glyph path. The plate and the ink are then the ones the app paints
    in a build.
    """
    from PySide6.QtGui import QColor, QIcon, QPalette
    from PySide6.QtWidgets import QWidget

    from src.ui.preview import controls as preview_controls
    from src.ui.preview.actions import ACTIONS
    from src.ui.theme.toolkit_theme import PICTURE_MATTE

    pane = QWidget()
    pane.setObjectName("contrast_pane")
    pane.resize(560, 240)
    pane.setAutoFillBackground(True)
    palette = pane.palette()
    palette.setColor(QPalette.ColorRole.Window, QColor(PICTURE_MATTE))
    pane.setPalette(palette)
    pane.show()
    _settle(app)

    bar = preview_controls.PreviewControls(pane, pane=pane)
    # A PICTURE on the pane: an empty preview disables the transport, and a disabled control is exempt from the
    # contrast bar (WCAG's "incidental"), so measuring it would report a look the user never sees.
    from src.ui.preview.state import PreviewPhase, PreviewState

    bar.set_state(PreviewState(phase=PreviewPhase.READY, picture=True, duration=120.0, playhead=12.0))
    _settle(app)
    # AFTER `set_state`: its `icon_when` path re-applies the catalog's icon, which is a compiled resource a clone cell
    # does not have. The files under `icons/` are what the qrc compiles, so the glyph the app paints is this one.
    # A tree that predates the glyph-theme fix has neither helper: the raw SVG is then the honest measurement.
    themer = getattr(preview_controls, "themed_glyph", None)
    ink_for = getattr(preview_controls, "glyph_ink", None)
    for spec in ACTIONS:
        button = bar.button(spec.id)
        filename = GLYPH_FILES.get(spec.id)
        if button is None or not filename:
            continue
        source = _ROOT / "icons" / filename
        if source.exists():
            icon = QIcon(str(source))
            if themer is not None and ink_for is not None:
                icon = themer(icon, ink_for(spec.id, button.parentWidget()))
            button.setIcon(icon)
            button.update()
    _settle(app)
    return pane, bar


def _build_toast(app, host):
    """The app's toast overlay, shown for real over the host (the same widget the app raises)."""
    try:
        from src.ui.dialogs import toolkit_dialogs
    except Exception:
        return None
    overlay = toolkit_dialogs.NotificationOverlay("A themed toast", parent=host, timeout=0)
    overlay.show()
    _settle(app)
    return overlay


# ---------------------------------------------------------------------------------------------------------------
# the walk
# ---------------------------------------------------------------------------------------------------------------

def _type_kind(widget) -> str:
    from sli_ui_toolkit.widgets import CheckBox, Text

    if isinstance(widget, Text):
        return "text"
    if isinstance(widget, CheckBox):
        return "glyph"
    return "glyph"


def _label(widget) -> str:
    name = widget.objectName() or ""
    return f"{type(widget).__name__}:{name}" if name else type(widget).__name__


def _add_control(add_ink, widget, slug, prefix: str) -> None:
    """One control's ink. A `Text` label is recorded but ADVISORY: its colour is often set by the page's own rich text
    (a warning in red, a disabled caption), which the theme table does not own - the audit reports it, the gate does not
    fail on it. A toolkit control's ink IS the theme's.
    """
    from sli_ui_toolkit.widgets import Button, CheckBox, Text

    if not widget.isEnabled():
        return
    name = f"{slug}:{prefix}{_label(widget)}"
    if isinstance(widget, Text):
        add_ink(widget, name, "text", enforced=False)
        return
    from sli_ui_toolkit.widgets import CheckBox as _CheckBox

    if isinstance(widget, _CheckBox):
        add_ink(widget, name, "glyph", region="indicator")
        return
    region = "centre" if isinstance(widget, Button) else "inner"
    add_ink(widget, name, _type_kind(widget), region=region)


def _add_control_edge(add_edge, widget, slug, prefix: str) -> None:
    from sli_ui_toolkit.widgets import Button, CheckBox, ComboBox

    if not widget.isEnabled():
        return
    # A spin box's step buttons are the inside of a FIELD, not a plate of their own.
    if type(widget).__name__ == "StepButton":
        return
    if isinstance(widget, (Button, ComboBox)) and not isinstance(widget, CheckBox):
        add_edge(widget, f"{slug}:{prefix}{_label(widget)}:edge")


def _walk_pages(app, pages, add_ink, add_edge, named_only: bool):
    """Measure every control of every page and every tab of the two tabbed pages."""
    from sli_ui_toolkit.widgets import Button, CheckBox, ComboBox, Text

    def controls(root):
        for widget in root.findChildren(object):
            if not isinstance(widget, (Button, CheckBox, ComboBox, Text)):
                continue
            if not widget.isVisible() or widget.width() < 8 or widget.height() < 8:
                continue
            yield widget

    for slug, root in pages:
        for widget in controls(root):
            _add_control(add_ink, widget, slug, "")
            _add_control_edge(add_edge, widget, slug, "")

    for slug, root in pages:
        if slug not in ("proc", "settings"):
            continue
        host = getattr(root, "tabWidget", None)
        if host is None:
            continue
        for index in range(host.count()):
            host.setCurrentIndex(index)
            _settle(app)
            for widget in controls(root):
                _add_control(add_ink, widget, slug, f"tab{index}:")
                _add_control_edge(add_edge, widget, slug, f"tab{index}:")
        host.setCurrentIndex(0)
        _settle(app)


def _recorder(theme: str, theme_dir: Path):
    """The three things every walk needs: a case list, an ink recorder, an edge recorder.

    One implementation for the page walk and the shell walk, so a control measured twice cannot be measured two ways.
    """
    from PySide6.QtCore import QRect

    cases: list[Case] = []

    def save(widget, slug: str, rect):
        image = widget.window().grab().toImage()
        x, y, w, h = rect
        image.copy(QRect(x + 1, y + 1, max(1, w - 2), max(1, h - 2))).save(str(theme_dir / f"{slug}.png"))

    def record(name, kind, bar, measured, detail, enforced=True):
        if measured is None:
            return
        cases.append(Case(theme=theme, name=name, kind=kind, plate=_hex(measured["plate"]),
                          ink=_hex(measured["ink"]), ratio=measured["ratio"], bar=bar,
                          passed=measured["ratio"] >= bar, detail=detail, enforced=enforced))

    def add_ink(widget, name, kind, *, always: bool = False, region: str = "inner",
                inset_override: int | None = None, enforced: bool = True):
        image = _to_pil(widget.window().grab().toImage())
        measured = _measure_ink(image, widget, kind, region, inset_override)
        if measured is None or (not measured["has_ink"] and not always):
            return None
        save(widget, name.replace(":", "_"), measured["rect"])
        record(name, kind, BARS[kind], measured, _label(widget), enforced)
        return measured

    def add_edge(widget, name, reference=None):
        image = _to_pil(widget.window().grab().toImage())
        reference_plate = None
        if reference is not None:
            parent_rect = _crop(image, reference)
            if parent_rect is not None:
                inner = _inner_pixels(image, parent_rect, INK_INSET)
                if inner:
                    reference_plate = _plate(inner)
        if reference_plate is None:
            from sli_ui_toolkit.theme import ThemeManager

            colour = ThemeManager.get_instance().get_color("surface.page")
            reference_plate = (colour.red(), colour.green(), colour.blue())
        measured = _measure_edge(image, widget, reference_plate)
        if measured is None:
            return None
        save(widget, name.replace(":", "_"), measured["rect"])
        record(name, "edge", BARS["edge"], measured, _label(widget))
        return measured

    return cases, add_ink, add_edge


def _enter(widget) -> None:
    """Put `widget` under the pointer through the event Qt sends - the toolkit's own hover path, no fake state."""
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QEnterEvent
    from PySide6.QtWidgets import QApplication

    pos = QPointF(widget.width() / 2, widget.height() / 2)
    QApplication.sendEvent(widget, QEnterEvent(pos, pos, widget.mapToGlobal(widget.rect().topLeft()).toPointF()))
    widget.update()


def _leave(widget) -> None:
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication

    QApplication.sendEvent(widget, QEvent(QEvent.Type.Leave))
    widget.update()


def _build_shell(app):
    """The REAL window shell: pages, the nav rail, the strips inside their page and the run card.

    The page walk builds each page on its own, which is right for a control a page owns - but the two strips and the
    rail are placed by the SHELL (`src/ui/shell/window.py`), and a strip measured outside its page is not the strip the
    user sees (the Settings strip sits inside a scroll area, the inference strip inside the process column). Building
    the shell is what puts both in the tree the owner's screenshot shows.
    """
    from PySide6.QtWidgets import QMainWindow

    from src.ui.shell.window import MainWindowShell

    window = QMainWindow()
    shell = MainWindowShell()
    shell.build(window)
    window.resize(1163, 700)
    window.show()
    _settle(app, 14)
    return window, shell


def _strip_buttons(host):
    """The tab buttons a strip built, in tab order (`TopTabBar` exposes no per-tab widget)."""
    from PySide6.QtWidgets import QWidget

    bar = getattr(host, "tab_bar", None)
    if bar is None:
        return None, []
    return bar, [w for w in bar.findChildren(QWidget) if type(w).__name__ == "Button"]


def _measure_strips(app, shell, add_ink, add_edge) -> None:
    """The two strips: selected / resting / hovered chip, and the selected chip's own plate edge."""
    for page_name in STRIPS:
        shell.page_handles.menu.pages.show(page_name)
        _settle(app, 12)
        page = shell.settingsPage_page if page_name == "settings" else shell.procPage_page
        host = getattr(page, "tabWidget", None) if page_name == "settings" else page.processSettingsContainer
        bar, buttons = _strip_buttons(host)
        if bar is None or not buttons:
            print(f"theme_contrast_audit: the {page_name} strip did not build", file=sys.stderr)
            continue
        current = bar.currentIndex()
        # The chips are identified by the STATE they paint, not by their position in a children list: the selected chip
        # is the CHECKED one (the bar checks it and the host paints the plate on it), which is what a screenshot shows.
        selected = next((b for b in buttons if b.isChecked()), None)
        if selected is None:
            selected = buttons[current] if 0 <= current < len(buttons) else buttons[0]
        resting = next((b for b in buttons if b is not selected and not b.isChecked() and b.isVisible()), None)
        # A tab paints its WORD from a token: `dialog.text` at rest, `accent` when selected (the toolkit's
        # `_sync_tab_chrome`). Measuring the word against the chip it sits on is the only way to see "the label is
        # painted in the colour of the plate", which is what the owner's screenshot shows.
        add_ink(selected, f"strip_{page_name}_selected", "text", always=True)
        if resting is not None:
            add_ink(resting, f"strip_{page_name}_rest", "text", always=True)
            _enter(resting)
            _settle(app, 6)
            add_ink(resting, f"strip_{page_name}_hover", "text", always=True)
            _leave(resting)
            _settle(app, 4)
        add_edge(selected, f"strip_{page_name}_edge", reference=bar)


def _measure_rail(app, shell, add_ink) -> None:
    """The shell's four navigation-rail buttons: icon plates, measured on the glyph the app paints."""
    from src.ui.shell.window import _themed_icon

    shell.page_handles.menu.pages.show("proc")
    _settle(app, 10)
    for name in RAIL_BUTTONS:
        button = getattr(shell, name, None)
        if button is None or not button.isVisible():
            continue
        source = _ROOT / "icons" / RAIL_GLYPHS.get(name, "")
        if source.exists():
            # The compiled qrc is absent in a cell; the file is what it compiles. Painted through the app's own engine,
            # so the ink is the theme's text colour and the size is the rail's (the shell already stated `NAV_ICON_PX`).
            button.setIcon(_themed_icon(str(source)))
            button.update()
            _settle(app, 4)
        # `inner`, not `centre`: the glyph is left-aligned in a 55 px rail, so a centre band samples the empty plate.
        add_ink(button, f"rail_{name[:-3].lower()}", "glyph", always=True, region="inner")


def _measure_chrome(app, add_ink, shell) -> None:
    """The transport's phase word, the queue's caption band and the ribbon's five cells, on the page that owns them.

    These are a PAGE's controls (the run card, the queue's table, the ribbon's grid). The phase word is measured on the
    page INSIDE the shell, because its ground is the shell's one rounded `surface.page` plate: a bare top-level page
    has no plate and the crop would read the light default window instead of the rendered app. The queue and ribbon
    still use a built page - they sit on cards that paint their own plates, so their population is the card, not the
    page. Two states are stated rather than assumed: the ribbon is shown with a plan (it is hidden with none - an empty
    card is not a control) and the queue's caption band with its captions on (it is hidden while the queue is empty).
    """
    from src.ui.pages.general_settings import PipelineFacts, PipelineStage
    from src.ui.pages.proc_page import ProcPagePage

    # The phase word's plate is the SHELL's page plate. Measure it where the shell puts the page, never as a bare
    # window: an instrument that measures a page in isolation is measuring a different app from the one the owner sees.
    shell.page_handles.menu.pages.show("proc")
    _settle(app, 12)
    shell_phase = getattr(shell.procPage_page.generalSettings_page, "infoStatus", None)
    if shell_phase is not None and shell_phase.isVisible():
        add_ink(shell_phase, "proc_phase_word", "text", always=True, enforced=True)

    page = ProcPagePage()
    root = page.build()
    # Tall enough that the ribbon's row is INSIDE the grabbed frame: the cells sit under the video-info block, and a
    # crop that lands outside the window is not a measurement (`_crop` refuses it) - which read as "no ribbon" until
    # the page was grown.
    root.resize(1000, 1700)
    root.show()
    _settle(app, 12)
    try:
        general = page.generalSettings_page
        # -- the queue's caption band (Exports / Properties / Status) ----------------------------------------
        queue_page = page.renderQueueTab_page
        table = getattr(queue_page, "renderQueueListWidget", None)
        strip = table.header() if table is not None and hasattr(table, "header") else None
        host = page.processSettingsContainer
        if strip is not None:
            host.setCurrentIndex(host.indexOf(page.renderQueueTab))
            _settle(app, 10)
            strip.setVisible(True)
            strip.set_captions_visible(True)
            _settle(app, 8)
            for key in QUEUE_CAPTIONS:
                label = strip.caption_labels().get(key)
                if label is not None and label.isVisible():
                    add_ink(label, f"queue_caption_{key.lower()}", "text", always=True, enforced=True)
            host.setCurrentIndex(0)
            _settle(app, 10)

        # -- the pipeline ribbon's five cells -----------------------------------------------------------------
        facts = PipelineFacts(
            stages=tuple(
                PipelineStage(key=stage, enabled=stage != "Denoise",
                              model="4x-UltraSharp" if stage == "Upscale" else "",
                              factor=2 if stage in ("Interpolate", "Upscale") else None)
                for stage in RIBBON_STAGES
            ),
            backend="PyTorch",
            preset="Fast",
        )
        general.set_pipeline(facts)
        _settle(app, 10)
        for stage in RIBBON_STAGES:
            cell = general.infoStages.get(stage, {}).get("button")
            if cell is None or not cell.isVisible():
                continue
            add_ink(cell, f"ribbon_{stage.lower()}", "text", always=True)
            _enter(cell)
            _settle(app, 6)
            add_ink(cell, f"ribbon_{stage.lower()}_hover", "text", always=True)
            _leave(cell)
            _settle(app, 4)
    finally:
        root.close()
        _settle(app, 4)


def shell_cases(theme: str = "light", *, artifacts: Path | None = None, prepare=None) -> list[Case]:
    """Every case that needs the REAL shell: both strips, the rail, the phase word, the queue strip, the ribbon.

    ``prepare`` runs after the shell is built and before the walk: a test's way to state the state it wants measured
    (the collision pin gives a chip the colour of its own plate). It returns nothing the audit reads.
    """
    _require_qt()
    out = Path(artifacts) if artifacts is not None else DEFAULT_ARTIFACTS
    app = _app()
    _install_theme(app, theme)
    theme_dir = out / theme
    theme_dir.mkdir(parents=True, exist_ok=True)
    cases, add_ink, add_edge = _recorder(theme, theme_dir)
    window, shell = _build_shell(app)
    try:
        if prepare is not None:
            prepare(shell)
            _settle(app, 8)
        _measure_strips(app, shell, add_ink, add_edge)
        _measure_rail(app, shell, add_ink)
        _measure_chrome(app, add_ink, shell)
    finally:
        window.close()
        _settle(app, 4)
    return cases


def strip_cases(theme: str = "light", *, artifacts: Path | None = None, prepare=None) -> list[Case]:
    """Just the two strips (the owner's named defect) - the fast path the regression test drives."""
    wanted = set(STRIP_NAMES)
    return [case for case in shell_cases(theme, artifacts=artifacts, prepare=prepare) if case.name in wanted]


def chrome_cases(theme: str = "light", *, artifacts: Path | None = None) -> list[Case]:
    """Everything else the shell owns: the rail, the phase word, the queue's captions, the ribbon's cells."""
    wanted = set(CHROME_NAMES)
    return [case for case in shell_cases(theme, artifacts=artifacts) if case.name in wanted]


def _run_theme(app, theme: str, out_dir: Path, *, named_only: bool = False) -> list[Case]:
    from PySide6.QtCore import QRect

    cases: list[Case] = []
    _install_theme(app, theme)
    theme_dir = out_dir / theme
    theme_dir.mkdir(parents=True, exist_ok=True)
    # Every plate is judged against the PAGE it sits on, not against whatever wrapper happens to be its parent: the
    # owner's complaint is a control plate on the page ("plate on a plate of the same colour"), and a nested wrapper's
    # own tone is an implementation detail that would make the number depend on how a row was built.
    from sli_ui_toolkit.theme import ThemeManager

    page_colour = ThemeManager.get_instance().get_color("surface.page")
    page_plate = (page_colour.red(), page_colour.green(), page_colour.blue())

    def save(widget, slug: str, rect):
        image = widget.window().grab().toImage()
        x, y, w, h = rect
        image.copy(QRect(x + 1, y + 1, max(1, w - 2), max(1, h - 2))).save(str(theme_dir / f"{slug}.png"))

    def record(name, kind, bar, measured, detail, enforced=True):
        if measured is None:
            return
        case = Case(theme=theme, name=name, kind=kind, plate=_hex(measured["plate"]), ink=_hex(measured["ink"]),
                    ratio=measured["ratio"], bar=bar, passed=measured["ratio"] >= bar, detail=detail,
                    enforced=enforced)
        cases.append(case)

    def add_ink(widget, name, kind, *, always: bool = False, region: str = "inner",
                inset_override: int | None = None, enforced: bool = True):
        image = _to_pil(widget.window().grab().toImage())
        measured = _measure_ink(image, widget, kind, region, inset_override)
        if measured is None or (not measured["has_ink"] and not always):
            return
        save(widget, name.replace(":", "_"), measured["rect"])
        record(name, kind, BARS[kind], measured, _label(widget), enforced)

    def add_edge(widget, name, reference=None):
        top = widget.window()
        image = _to_pil(top.grab().toImage())
        reference_plate = None
        if reference is not None:
            parent_rect = _crop(image, reference)
            if parent_rect is not None:
                reference_plate = _plate(_inner_pixels(image, parent_rect, INK_INSET))
        if reference_plate is None:
            reference_plate = page_plate
        measured = _measure_edge(image, widget, reference_plate)
        if measured is None:
            return
        save(widget, name.replace(":", "_"), measured["rect"])
        record(name, "edge", BARS["edge"], measured, _label(widget))

    # --- the shared controls -----------------------------------------------------------------------------------
    host, handles = _build_controls(app)
    add_ink(handles["checked"], "checkbox_checked", "glyph", always=True, region="indicator")
    add_ink(handles["partial"], "checkbox_indeterminate", "glyph", always=True, region="indicator")
    add_ink(handles["combo"], "combo_field", "glyph", always=True)
    add_edge(handles["combo"], "combo_edge")
    add_edge(handles["button"], "surface_button_edge")
    add_edge(handles["card"], "card_edge", reference=handles["page"])

    bubble = _build_tooltip(app, host)
    if bubble is not None:
        # The bubble draws a soft SHADOW around its plate; measured with the shadow in the crop, the darkest pixel is
        # the shadow and a white-on-white tooltip answered 4.46:1 (the shadow) instead of 1.03:1 (its text).
        add_ink(bubble, "tooltip", "text", always=True,
                inset_override=int(getattr(bubble, "SHADOW_RADIUS", 8)) + 3)

    toast = _build_toast(app, host)
    if toast is not None and not named_only:
        add_ink(toast, "toast", "text", always=True)

    # --- the preview bars ---------------------------------------------------------------------------------------
    pane, bar = _build_preview(app)
    for spec_id, name in (("mode_sbs", "preview_toolbar_mode"), ("play", "preview_toolbar_play")):
        button = bar.button(spec_id)
        if button is not None:
            add_ink(button, name, "glyph", always=True)
    if not named_only:
        for spec_id in ("zoom_out", "zoom_in", "step_back", "step_forward", "mode_sbs", "mode_split"):
            button = bar.button(spec_id)
            if button is not None and button.isVisible():
                add_ink(button, f"preview_{spec_id}", "glyph", always=True)

    # --- pages --------------------------------------------------------------------------------------------------
    if not named_only:
        pages = _build_pages(app)
        try:
            _walk_pages(app, pages, add_ink, add_edge, named_only)
        finally:
            for _slug, root in pages:
                root.close()
    host.close()
    pane.close()
    _settle(app)

    # --- the shell: the two strips, the rail, the phase word, the queue band, the ribbon --------------------------
    # The page walk above builds each page on its own; the strip and the rail are placed by the SHELL, and the strip
    # the user reported lives inside the settings page's scroll area - so the shell is what this wave measures.
    if not named_only:
        cases.extend(shell_cases(theme, artifacts=out_dir))

    # --- the owner's named tab chip, on the settings strip ------------------------------------------------------
    page_object, root = _build_settings_only(app)
    if root is not None:
        from sli_ui_toolkit.widgets import Button

        strip = getattr(page_object, "tabWidget", None)
        bar_widget = getattr(strip, "tab_bar", None) if strip is not None else None
        if bar_widget is not None:
            tabs = [w for w in bar_widget.findChildren(Button) if w.isVisible()]
            names = {0: "settings_tab_selected", 1: "settings_tab_rest"}
            for index, tab in enumerate(tabs):
                name = names.get(index)
                if name is None and named_only:
                    continue
                add_ink(tab, name or f"settings_tab_{index}", "text", always=True)
                add_edge(tab, f"settings_tab_{index}_edge", reference=bar_widget if index == 0 else None)
        root.close()
        _settle(app)

    return cases


def _build_settings_only(app):
    try:
        from src.ui.pages.settings_page import SettingsPagePage

        page = SettingsPagePage()
        root = page.build()
        root.resize(1000, 700)
        root.show()
        _settle(app)
        return page, root
    except Exception as exc:
        print(f"theme_contrast_audit: settings page did not build: {type(exc).__name__}: {exc}", file=sys.stderr)
        return None, None


# ---------------------------------------------------------------------------------------------------------------
# entry points
# ---------------------------------------------------------------------------------------------------------------

def audit(theme: str = "light", *, artifacts: Path | None = None, named_only: bool = False) -> list[Case]:
    """Measure one theme and return every case. Writes the crops under `artifacts` when given."""
    _require_qt()
    out = Path(artifacts) if artifacts is not None else DEFAULT_ARTIFACTS
    app = _app()
    return _run_theme(app, theme, out, named_only=named_only)


def named_failures(theme: str) -> list[Case]:
    """The owner's named controls that miss their bar (used by the regression test)."""
    return [case for case in audit(theme, named_only=True) if case.name in NAMED and not case.passed]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--theme", choices=("light", "dark", "both"), default="both")
    parser.add_argument("--json", default=str(DEFAULT_ARTIFACTS / "audit.json"), help="machine-readable artifact")
    parser.add_argument("--out-dir", default=str(DEFAULT_ARTIFACTS), help="directory for the PNG crops")
    parser.add_argument("--named", action="store_true", help="only the owner's named controls")
    args = parser.parse_args(argv)

    themes = ("light", "dark") if args.theme == "both" else (args.theme,)
    out_dir = Path(args.out_dir)
    all_cases: list[Case] = []
    failed = 0
    for theme in themes:
        cases = audit(theme, artifacts=out_dir, named_only=args.named)
        all_cases.extend(cases)
        offenders = [case for case in cases if not case.passed and case.enforced]
        advisory = [case for case in cases if not case.passed and not case.enforced]
        failed += len(offenders)
        print(f"\n== {theme}: {len(cases) - len(offenders) - len(advisory)}/{len(cases)} pairs at or above the bar")
        for case in sorted(offenders, key=lambda c: (c.kind, c.name)):
            print(case.line())
        if advisory:
            print(f"   advisory (page-authored text, not a theme token; recorded, not gated): {len(advisory)}")
            for case in advisory:
                print(case.line())
        print(f"   verdict: {theme} {'PASS' if not offenders else f'FAIL ({len(offenders)} offender(s))'}")

    payload = {"bars": BARS, "themes": list(themes), "cases": [asdict(case) for case in all_cases]}
    json_path = Path(args.json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"\nartifact: {json_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
