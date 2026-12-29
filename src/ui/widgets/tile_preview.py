"""Five tile previews playing the mockup's own rendered animation.

Page contract (the wiring lane owns this, this module never creates a timer):

* The page creates a single ``QTimer`` at ~30 fps (``setTimerType(Qt.PreciseTimer)``), starts it in
  ``showEvent`` and stops it in ``hideEvent``. This widget has no timer and never reads the wall clock.
* On every tick the page computes ``dt`` once and calls ``advance(dt)`` on every tile, so all five see
  the same phase. ``update()`` self-coalesces; no tile repaints on its own.
* The page calls ``set_running(bool)`` to say whether the deck is animating. With ``running=False``,
  ``advance`` is a no-op and consecutive renders are byte-identical.
* Reduced motion is the page's decision: it calls ``set_still(True)``. That jumps to the one still
  moment (``STILL_PHASE`` seconds) and holds it forever, byte-identically.

The picture is no longer drawn here: it is the mockup's own canvas animation, rendered to
``src/resources/tiles/<file>.webp`` (15 fps). Each effect also ships a genuinely authored square render
(``<file>_square.webp``, 240x240) and a button-sized one (``<file>_square_small.webp``, 96x96); the tile
picks the shape its own geometry asks for, so a near-square deck face is not a letterboxed wide loop (owner,
2026-12-05). A ``QMovie`` decodes those frames with ``CacheNone`` and
is paused immediately after ``start()``, so it keeps no timer of its own; ``advance`` steps it with
``jumpToNextFrame()`` (sequential stepping wraps by itself - ``jumpToFrame()`` is unsupported by the
WebP plugin on this machine). A missing asset paints only the neutral plate, never an exception.

Fit rule (measured 2026-12-07). The SLOT picks the family:
a slot at or below ``SQUARE_RATIO`` (1.30) gets the square render, anything wider the wide loop, and a square
slot under 96 px the button render. Whichever frame is loaded then FILLS the slot with one uniform scale
(:func:`_covered_rect`): the picture covers the slot, never a plate band. The deck's two host slots are at
the RENDERS' own ratios - the face is 174x174 (1:1, the 240x240 square render) and the open stage's header
126x84 (3:2, the 240x160 wide loop) - so in both the covering fit is the identity and nothing is cropped
(measured 2026-12-07).
The plate is still painted under the rounded clip and shows only through the corners.

Language (measured 2026-12-07). The artwork is localized too: every shape
resolves ``<stem>.<lang>.<ext>`` first (``interp.ru.webp``, ``interp_square.ru.webp``,
``interp_square_small.ru.webp``) and falls back to the bare ``<stem>.<ext>`` when that file is absent, so a
half-translated pack is a supported state, not a blank tile. The page calls :meth:`TilePreview.set_language`
with ``i18n``'s language at build and on every retranslate; the switch reloads the layer and seeks to the
frame the old one was showing, so a playing clip keeps its phase (no restart, no jump) and a still stays byte
identical on the one fixed moment.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QMovie, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import QWidget

from sli_ui_toolkit.managers import scaled_px

#: The five effects accepted by :class:`TilePreview`.
TILE_EFFECTS = ("interpolation", "compression", "denoise", "deblur", "upscale")

#: The asset filenames are the mockup's short stage names, not the effect names above.
_ASSET_FILES = {
    "interpolation": "interp.webp",
    "compression": "decomp.webp",
    "denoise": "denoise.webp",
    "deblur": "deblur.webp",
    "upscale": "upscale.webp",
}
#: The square and button renders of the same composition, authored at their own width (not cropped/padded
#: wide frames). Same fps and loop length, so the three shapes stay interchangeable.
_SQUARE_ASSET_FILES = {effect: f"{name[:-5]}_square.webp" for effect, name in _ASSET_FILES.items()}
_SMALL_ASSET_FILES = {effect: f"{name[:-5]}_square_small.webp" for effect, name in _ASSET_FILES.items()}
FRAME_RATE = 15
#: The slot ratio at or below which the slot asks for the square composition (see `_family_for_slot`).
SQUARE_RATIO = 1.30
#: A language code that may name an asset: two to eight letters, optionally a region (`pt-BR`). Anything else
#: (a path, a blank, a full locale with dots) is not a code and must never reach a filename.
_LANGUAGE_RE = re.compile(r"[a-z]{2,8}(?:[-_][a-z0-9]{2,8})?")
#: Seconds per still moment, and the frame it lands on (t = 1.3 s -> frame 20).
STILL_PHASE = 1.3
STILL_FRAME = round(STILL_PHASE * FRAME_RATE)
#: A stalled page clock must not decode a whole loop in one callback.
MAX_CATCHUP_FRAMES = 3

# Kept as plain ints, not a module-level QColor: the ui-gates `theme-read-at-build` rule forbids a
# colour literal evaluated at import, and the QColor is built in __init__ when a tile is actually made.
_DEFAULT_ACCENT_RGB = (88, 214, 194)
_PLATE_RGB = (0x16, 0x19, 0x22)  # #161922
_MIN_WIDTH, _MIN_HEIGHT = 80, 60


def _assets_dir() -> Path:
    """Tile loops under the central resource tree, or its mirror inside a frozen bundle."""
    frozen = getattr(sys, "_MEIPASS", None)
    if frozen:
        return Path(frozen) / "src" / "resources" / "tiles"
    return Path(__file__).resolve().parents[2] / "resources" / "tiles"


def _language_code(language) -> str:
    """A language code safe to put in a filename, or ``""`` (the bare asset) for anything else."""
    code = str(language or "").strip().lower()
    return code if _LANGUAGE_RE.fullmatch(code) else ""


def _localised_name(bare: str, language: str) -> str:
    """``<stem>.<lang>.<ext>`` when that file exists, else today's bare ``<stem>.<ext>``.

    A missing translation is a supported state, not a bug: the artwork (like the catalogue) is filled in
    slices, and the bare file is the render the app shipped before the language layers existed.
    """
    stem, dot, ext = bare.rpartition(".")
    if not dot or not language:
        return bare
    candidate = f"{stem}.{language}.{ext}"
    return candidate if (_assets_dir() / candidate).is_file() else bare


def _covered_rect(frame_w: int, frame_h: int, rect: QRectF) -> QRectF:
    """Where to draw a loaded frame so it FILLS ``rect`` with one uniform scale (no plate bands).

    The one fit rule for every family (measured 2026-12-07). The square renders are authored with their scene
    reaching all four edges, and the wide loop at 3:2, so filling a slot at the render's own ratio is the
    identity - the picture is shown whole. A slot at another ratio keeps the full width and gives up a
    top/bottom sliver, never a bar; containing instead is what left the deck's earlier face with 13 px of
    plate on each side.
    """
    if frame_w <= 0 or frame_h <= 0 or rect.width() <= 0 or rect.height() <= 0:
        return QRectF(rect)
    scale = max(rect.width() / frame_w, rect.height() / frame_h)
    w, h = frame_w * scale, frame_h * scale
    return QRectF(
        rect.x() + (rect.width() - w) / 2.0,
        rect.y() + (rect.height() - h) / 2.0,
        w, h,
    )


def _family_for_slot(width: int, height: int) -> str:
    """The shape family a slot asks for: ``square`` (near-square) or ``wide``.

    The deck's face is 174x174 (ratio 1.0) and the open stage's header 126x84 (1.5); ``SQUARE_RATIO`` sits
    between them, so the face asks for the square composition and the header for the wide loop. The 96 px
    button render is the square family at a small size (`TilePreview._apply_shape`). The threshold is the
    SLOT's ratio, never the asset's: the wide loop is 240x160 (1.5), and reading the asset's own ratio would
    move the 1.5 header onto the square render.
    """
    if width <= 0 or height <= 0:
        return "wide"
    return "square" if width / height <= SQUARE_RATIO else "wide"


class TilePreview(QWidget):
    """A small animated preview of one effect. No timer, no wall-clock reads, no unseeded randomness."""

    #: The deck must not mask this widget: `paintEvent` clips its own plate with an antialiased path, and a QWidget
    #: mask is a 1-bit region that would cut that arc into jagged steps (measured 2026-12-05).
    paints_own_corners = True

    def __init__(self, effect: str, parent=None):
        super().__init__(parent)
        if effect not in TILE_EFFECTS:
            raise ValueError(f"unknown tile effect {effect!r}; expected one of {TILE_EFFECTS}")
        self._effect = effect
        self._phase = 0.0
        self._accum = 0.0
        self._running = True
        self._still = False
        #: Pointer truth only: whether the pointer is over the card. Never a playback gate of its own.
        self._hovered = False
        #: Explicit playback gate. None keeps the face's default hover-gated behaviour (`playing == hovered`);
        #: True/False override it so an always-playing header is not encoded as "hovered".
        self._play_gate: bool | None = None
        #: True when the host asked for always-play (the open stage's header), independent of pointer events.
        self._always_play = False
        self._accent = QColor(*_DEFAULT_ACCENT_RGB)
        self._plate = QColor(*_PLATE_RGB)
        #: Corner radius in DESIGN px; the deck restates it per slot (face 16, header 12) - a
        #: mismatch against the deck's well radius leaves a dark crescent of well showing inside
        #: this widget's own arc at the corners (measured on the header slot, 2026-12-14).
        self._corner_radius_design = 16
        #: Paint alpha, driven by the tile deck's handover crossfade (`set_paint_alpha`) - the picture fades in its
        #: OWN painting, so no offscreen effect is involved and the rounded mask stays intact.
        self._paint_alpha = 1.0
        self._movie: QMovie | None = None
        self._frame_pixmap = QPixmap()
        #: Which authored render is loaded; chosen again when the slot's geometry changes.
        self._shape = "wide"
        self._family: str | None = None
        self._asset_name = _ASSET_FILES[effect]
        #: The artwork's language (see `set_language`); ``""`` is today's bare file, the first-authored render.
        self._language = ""
        self._ever_visible = False
        self._load_asset(_ASSET_FILES[effect])
        # NOT opaque: the picture is a ROUNDED plate, and an opaque widget paints its whole RECT first - the
        # square corners then cover the parent's rounded slot and read as "the picture has square corners"
        # ((measured 2026-12-04), third report of it; the same idiom as the sibling app's `_rounded_top_pixmap`, where the
        # rounded alpha lives in the pixmap and the square plate is never painted over it). A non-opaque child lets
        # the parent's plate show through the corners.
        self.setAttribute(Qt.WA_OpaquePaintEvent, False)
        # Translucent so Qt does not erase the widget with the palette Window brush before `paintEvent`: that erase
        # is what painted the square corners even after the plate's own fill was clipped.
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setMinimumSize(_MIN_WIDTH, _MIN_HEIGHT)

    def _load_asset(self, name: str) -> None:
        """Load ``name`` into the paused ``QMovie``, keeping any already-loaded frame when nothing changes."""
        if name == self._asset_name and self._movie is not None:
            return
        if self._movie is not None:
            self._movie.stop()
        self._movie = None
        self._frame_pixmap = QPixmap()
        self._asset_name = name
        path = _assets_dir() / name
        try:
            if path.is_file():
                movie = QMovie(str(path))
                movie.setCacheMode(QMovie.CacheNone)
                # start() decodes frame 0; pausing immediately removes the movie's own timer while
                # leaving currentPixmap()/jumpToNextFrame() usable. QMovie(path) (not a QFile device)
                # is required: with the device constructor jumpToNextFrame() fails on the last frame.
                movie.start()
                movie.setPaused(True)
                if movie.isValid():
                    # The FIRST frame can still be in flight here (measured live 2026-12-04: four of the five
                    # larger files answered a null `currentPixmap()` at this instant and the old `isNull()` gate
                    # dropped those movies for good - four blank tiles, one working). Keep the movie; the plate is
                    # painted until a frame lands, and `jumpToFrame(0)` makes the first one arrive now.
                    self._movie = movie
                    movie.jumpToFrame(0)
                    self._frame_pixmap = movie.currentPixmap()
        except (OSError, RuntimeError, TypeError):
            self._movie = None

    def _apply_shape(self) -> None:
        """Pick the authored render the current slot asks for (wide / square / small).

        The wide-vs-square choice is LATCHED at the first visible size. The deck morphs the face through wide
        intermediate rectangles when a tile opens or closes (open: hidden at 530x226, close: 441x207 on the way
        back to 174x174); re-reading the aspect on every one of those would reload the wrong loop in the middle
        of the animation. The face is square for its resting slot, the header is wide for its 126x84 slot, and
        the square family may still drop to the 96 px render when the slot shrinks below 96 px (the mini).
        """
        if self._ever_visible and not self.isVisible():
            return
        width, height = self.width(), self.height()
        if width <= 0 or height <= 0:
            return
        if self._family is None:
            self._family = _family_for_slot(width, height)
        if self._family == "square" and max(width, height) <= 96:
            shape = "small"
        else:
            shape = self._family
        if shape == self._shape and self._movie is not None:
            return
        self._shape = shape
        self._load_asset(self._asset_name_for(shape))
        if self._still and self._movie is not None:
            self._phase = STILL_PHASE
            self._accum = 0.0
            self._seek_to_frame(STILL_FRAME)

    def _asset_name_for(self, shape: str) -> str:
        """The file this effect's ``shape`` has in the active language (bare name when untranslated)."""
        table = {"wide": _ASSET_FILES, "square": _SQUARE_ASSET_FILES, "small": _SMALL_ASSET_FILES}[shape]
        return _localised_name(table[self._effect], self._language)

    # ---- page-facing interface ---------------------------------------------------------------

    @property
    def effect(self) -> str:
        return self._effect

    @property
    def language(self) -> str:
        """The artwork's language (``""`` = the bare file)."""
        return self._language

    def set_language(self, language: str | None) -> None:
        """Act on the page's language: play ``<stem>.<lang>.<ext>``, or the bare file when it is absent.

        Called from the page's ``retranslate(language)``, so both pictures of every stage follow ``i18n`` at
        build and on every switch. Only the layer changes: ``_phase``, the accumulated remainder and the still
        moment are carried over and the new layer is seeked to the frame the old one was showing, so a playing
        clip neither restarts nor jumps (the language files are the same loop at the same 15 fps) and a still
        stays byte-identical on its fixed frame. A dead channel (unknown code, no file) leaves the bare
        render up - the same fallback rule as a missing catalogue key.
        """
        code = _language_code(language)
        if code == self._language:
            return
        self._language = code
        self._reload_asset_for_language()

    def _reload_asset_for_language(self) -> None:
        """Swap the loaded file for the active language, keeping the frame the old one was on."""
        name = self._asset_name_for(self._shape)
        if name == self._asset_name and self._movie is not None:
            return
        frame = int(self._movie.currentFrameNumber()) if self._movie is not None else 0
        self._load_asset(name)
        self._seek_to_frame(STILL_FRAME if self._still else max(0, frame))

    def _seek_to_frame(self, frame: int) -> None:
        """Rewind the loaded movie and step to ``frame``.

        ``jumpToFrame()`` returns False on the WebP plugin of this machine, so a seek is restart-and-step;
        a step past the last frame stops at it (the caller's phase is not reset here).
        """
        movie = self._movie
        if movie is None:
            return
        movie.stop()
        movie.start()
        movie.setPaused(True)
        for _ in range(max(0, int(frame))):
            if not movie.jumpToNextFrame():
                break
        pixmap = movie.currentPixmap()
        if not pixmap.isNull():
            self._frame_pixmap = pixmap
        self.update()

    def set_running(self, running: bool) -> None:
        """Mark the need to repaint; the page's clock decides when ``advance`` is actually called."""
        self._running = bool(running)
        self.update()

    @property
    def hovered(self) -> bool:
        """Whether the pointer is over the card."""
        return bool(self._hovered)

    @property
    def always_play(self) -> bool:
        """Whether the host started this preview with ``set_always_play()`` (the open-stage header)."""
        return bool(self._always_play)

    @property
    def playing(self) -> bool:
        """The effective play gate: explicit gate/always-play when set, else pointer hover (the face)."""
        if self._play_gate is not None:
            return bool(self._play_gate)
        return bool(self._hovered)

    def advance(self, seconds: float) -> None:
        """Advance this tile by the page's ``dt``. No-op when not playing, still, paused or hidden."""
        if self._still or not self.playing or not self._running or self._movie is None or not self.isVisible():
            return
        step = float(seconds)
        if step <= 0.0 or not math.isfinite(step):
            return
        self._phase += step
        self._accum += step
        frames = min(int(self._accum * FRAME_RATE), MAX_CATCHUP_FRAMES)
        if frames <= 0:
            return
        # Drop the remainder of a long stall: never carry a backlog of decoded frames.
        self._accum = max(0.0, self._accum - frames / FRAME_RATE)
        stepped = 0
        for _ in range(frames):
            if not self._movie.jumpToNextFrame():
                break
            stepped += 1
        if stepped:
            frame = self._movie.currentPixmap()
            if not frame.isNull():
                self._frame_pixmap = frame
            self.update()

    def set_hovered(self, hovered: bool) -> None:
        """Record pointer hover for a hover-gated face preview.

        (measured 2026-12-04) A face plays only while the pointer is over the card, and starts from the beginning.
        Entering rewinds to frame 0 and leaving rewinds back to it, so a resting card is always the same picture. When
        an explicit play gate is set (`set_playing` / `set_always_play`), this method records pointer truth only and
        never pauses or rewinds playback. Reduced motion outranks both: a still tile never plays.
        """
        hovered = bool(hovered)
        if hovered == self._hovered:
            return
        self._hovered = hovered
        if self._play_gate is None and self._movie is not None and not self._still:
            self._rewind_to_first_frame()
        self.update()

    def set_playing(self, playing: bool) -> None:
        """Set the explicit play gate, separate from pointer hover.

        A face leaves this unset so pointer hover gates its playback; an always-playing header calls
        ``set_always_play()`` (or ``set_playing(True)``). False pauses playback without touching pointer state.
        """
        self._play_gate = bool(playing)
        if not playing:
            self._always_play = False
        self.update()

    def set_always_play(self) -> None:
        """Tell the preview to play regardless of pointer hover (the open stage's header)."""
        self._always_play = True
        self._play_gate = True
        self.update()

    def _rewind_to_first_frame(self) -> None:
        """Frame 0, decoded: `jumpToFrame()` is unsupported by the WebP plugin, so restart the movie and pause it."""
        if self._movie is None:
            return
        self._phase = 0.0
        self._accum = 0.0
        self._seek_to_frame(0)

    def set_still(self, still: bool) -> None:
        """Pin to the mockup's still moment (reduced motion) or resume from that frame."""
        still = bool(still)
        if still and not self._still and self._movie is not None:
            self._phase = STILL_PHASE
            self._accum = 0.0
            # jumpToFrame() returns False on this plugin; rewind by restarting the movie, then step.
            self._seek_to_frame(STILL_FRAME)
        self._still = still
        if not still and not self.playing:
            self._rewind_to_first_frame()
        self.update()

    def set_accent(self, colour: QColor) -> None:
        """Keep the page's accent state. The picture itself uses the mockup's own palette."""
        self._accent = QColor(colour)
        self.update()

    def set_corner_radius(self, design_px: int) -> None:
        """The hosting deck states its slot radius (face 16 design px, header 12); default 16.

        Duck-typed by the deck: a hosted preview without this setter keeps its own radius.
        """
        radius = max(0, int(design_px))
        if radius == self._corner_radius_design:
            return
        self._corner_radius_design = radius
        self.update()

    def set_paint_alpha(self, alpha: float) -> None:
        """Fade the whole picture (plate included) without an offscreen effect.

        The tile deck swaps its face picture for the stage header at the end of a flight; the two live in the SAME
        rect, so ramping this alpha on both crossfades one into the other with nothing empty underneath. An effect
        (`QGraphicsOpacityEffect`) would render the subtree offscreen and fight the rounded mask - this is the
        picture's own painting.
        """
        alpha = max(0.0, min(1.0, float(alpha)))
        if alpha == self._paint_alpha:
            return
        self._paint_alpha = alpha
        self.update()

    def scrub_report(self) -> dict:
        """What the picture is doing, for the control channel's `state:` verb.

        A custom-painted control answers through `scrub_report` (the channel's own extension point), and this
        preview has no cheap way for a probe to tell "the plate is up because the movie is gone" from "the movie is
        fine and this frame is dark": four tiles of five looked blank on the live window (2026-12-04) and a state
        read could not say why. `movie` is whether a movie is held at all, `frame` the current frame number, and
        `frame_null` whether the pixmap is still the plate. `alpha` is the deck's dissolve value (`set_paint_alpha`),
        so a live read can say how far a handover has gone instead of guessing from a screenshot.
        """
        movie = self._movie
        return {
            "effect": self._effect,
            "alpha": round(self._paint_alpha, 3),
            "asset": self._asset_name,
            "language": self._language,
            "shape": self._shape,
            "movie": movie is not None,
            "valid": bool(movie is not None and movie.isValid()),
            "frame": int(movie.currentFrameNumber()) if movie is not None else -1,
            "frames": int(movie.frameCount()) if movie is not None else 0,
            "frame_null": bool(self._frame_pixmap.isNull()),
            "still": self._still,
            "running": self._running,
            "hovered": bool(self._hovered),
            "playing": bool(self.playing),
        }

    # ---- Qt events --------------------------------------------------------------------------

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._apply_shape()
        self.update()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._ever_visible = True
        self._apply_shape()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        if self._paint_alpha < 1.0:
            painter.setOpacity(self._paint_alpha)     # the deck's handover crossfade, see set_paint_alpha
        rect = QRectF(self.rect())
        if self._frame_pixmap.isNull() and self._movie is not None:
            # The first frame may have been in flight when the tile was built; take it as soon as it exists
            # instead of leaving the plate up forever.
            self._frame_pixmap = self._movie.currentPixmap()
        frame = self._frame_pixmap
        radius = float(scaled_px(self._corner_radius_design))
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        # The PLATE is rounded too: filling the whole rect first paints the square corners the tile then shows.
        painter.setClipPath(path)
        painter.fillRect(rect, self._plate)
        if not frame.isNull() and rect.width() > 0 and rect.height() > 0:
            # One fit rule for every family: FILL the slot (cover). At the deck's own picture slots the ratio is the
            # render's, so this is the identity and the picture is shown whole; a slot at another ratio keeps the
            # full width and gives up a top/bottom sliver. Containing is what banded the earlier face with 13 px
            # of plate per side (measured 2026-12-07). One scaled draw.
            target = _covered_rect(frame.width(), frame.height(), rect)
            painter.drawPixmap(
                target,
                frame,
                QRectF(0.0, 0.0, float(frame.width()), float(frame.height())),
            )
        painter.end()
