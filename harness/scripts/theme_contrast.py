"""Readability of a theme, measured on the SCREENSHOT: WCAG contrast per region, for A/B between looks.

Why this exists (owner, 2026-12-04: "используй инструменты которые позволяли бы на скриншотах сравнить читаемость и
контрастность тем"): an eyeball comparison of two themes is an opinion. This one answers three questions with numbers:

  * **text on its plate** - the dominant plate colour versus the text pixels, as a WCAG ratio (4.5 is the AA floor for
    body text, 3.0 for large text and for a non-text glyph);
  * **did the glyphs survive at all** - the region's luminance RANGE: a white icon on paper has a range near zero even
    when the plate itself contrasts;
  * **is the plate distinct** - the region's own background against the page's, so "invisible tab" is a number too.

    python3 harness/scripts/theme_contrast.py shot.png --region rail=0,14,54,120 --region strip=123,36,430,24 ...
    python3 harness/scripts/theme_contrast.py shot.png --auto          # the shipped region set for the process page

A region is `name=x,y,w,h` in the screenshot's pixels. `--auto` uses the design layout of the process page at 1.0 on a
1163x900 window; a screenshot from another factor needs explicit regions (the tool prints the window size it found so a
wrong crop is visible, not silent).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _require_pil():
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover - the host has it; the message is the fallback
        print("theme_contrast: needs Pillow (python3 -m pip install --user pillow)", file=sys.stderr)
        raise SystemExit(2)
    return Image


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    """WCAG 2.x relative luminance of an sRGB colour."""

    def channel(value: int) -> float:
        c = value / 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(v) for v in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(first: tuple[int, int, int], second: tuple[int, int, int]) -> float:
    a, b = _relative_luminance(first), _relative_luminance(second)
    lighter, darker = max(a, b), min(a, b)
    return (lighter + 0.05) / (darker + 0.05)


def analyse(image, region: tuple[int, int, int, int]) -> dict:
    """The plate, the glyphs and the ratio for one crop.

    `plate` is the most common colour (the background dominates a widget); `ink` is the colour furthest from it by
    luminance among the pixels that appear at least 20 times (a 1-pixel antialias fringe is not text).
    """
    x, y, w, h = region
    crop = image.crop((x, y, x + w, y + h)).convert("RGB")
    pixels = list(crop.getdata())
    if not pixels:
        return {"error": "empty region"}
    # COUNT IN BUCKETS, not exact RGB: an antialiased glyph is a gradient, so no single text colour reaches 20 exact
    # pixels while a pale fringe colour does - the tool then reported "ink" as a whitish pixel and a 1.04 ratio for
    # perfectly readable text (measured 2026-12-04: the light theme's tab labels are #1b1d21, the tool answered 2.05 for
    # a neighbouring crop). A bucket of 8 levels per channel keeps the plate and the ink poles apart without merging
    # them; the bucket answers the DARKEST pixel that belongs to it, so the ratio is still between real colours.
    def _bucket(colour: tuple[int, int, int]) -> tuple[int, int, int]:
        return tuple(min(255, (value // 8) * 8 + 4) for value in colour)

    counts: dict[tuple[int, int, int], int] = {}
    darkest: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    for pixel in pixels:
        bucket = _bucket(pixel)
        counts[bucket] = counts.get(bucket, 0) + 1
        previous = darkest.get(bucket)
        if previous is None or _relative_luminance(pixel) < _relative_luminance(previous):
            darkest[bucket] = pixel
    plate_bucket = max(counts.items(), key=lambda kv: kv[1])[0]
    plate = darkest.get(plate_bucket, plate_bucket)
    candidates = [darkest[bucket] for bucket, count in counts.items() if count >= 20 and bucket != plate_bucket]
    if not candidates:
        return {"plate": plate, "ink": plate, "ratio": 1.0, "range": 0.0, "colours": len(counts)}
    ink = max(candidates, key=lambda colour: abs(_relative_luminance(colour) - _relative_luminance(plate)))
    luminance = sorted(_relative_luminance(pixel) for pixel in pixels)
    return {
        "plate": plate,
        "ink": ink,
        "ratio": contrast_ratio(plate, ink),
        "range": round(luminance[-1] - luminance[0], 3),
        "colours": len(counts),
    }


#: The process page at 1.0 on a 1163x900 window: rail, tab strip, the two fields, a deck face, the page background
#: beside a control, and the preview matte.
AUTO_REGIONS = {
    # Measured rects of the live widgets at 1.0 on a 1163x900 window (2026-12-04), not eyeballed: a region that misses
    # its text crop reports the plate against the plate and a 1.0 ratio, which is how a readable tab was once called
    # "2.05 contrast".
    "rail_button": (20, 20, 55, 45),          # homeBtn: the glyph on its plate
    "tab_strip_active": (112, 38, 80, 20),    # the selected tab's label
    "tab_strip_rest": (202, 40, 108, 18),     # "Encoder Options": an unselected tab's label
    "input_field": (131, 138, 448, 33),       # inputFileText
    "backend_combo": (479, 284, 100, 33),     # backendComboBox
    "deck_face_label": (200, 540, 120, 24),   # a stage tile's caption under its picture
    "page_beside_control": (640, 90, 60, 33), # the page plate beside a control (informational: 1.0 = uniform)
    "preview_matte": (640, 380, 200, 100),    # inside VideoPreview
}


def _parse_region(text: str) -> tuple[str, tuple[int, int, int, int]]:
    name, _, rect = text.partition("=")
    parts = [int(part) for part in rect.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(f"{text!r}: expected name=x,y,w,h")
    return name, (parts[0], parts[1], parts[2], parts[3])


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("screenshots", nargs="+", help="PNG screenshots (the same regions in each)")
    parser.add_argument("--region", action="append", type=_parse_region, default=[],
                        help="name=x,y,w,h (repeatable); default: --auto's set")
    parser.add_argument("--auto", action="store_true", help="use the shipped process-page regions")
    parser.add_argument("--floor", type=float, default=4.5, help="AA text floor (default 4.5)")
    args = parser.parse_args(argv)

    Image = _require_pil()
    regions = dict(args.region) if args.region else dict(AUTO_REGIONS) if args.auto else {}
    if not regions:
        parser.error("give --region or --auto")

    failures = 0
    for name in args.screenshots:
        with Image.open(name) as raw:
            image = raw.convert("RGB")
            print(f"\n== {name}  ({image.width}x{image.height})")
            print(f"   {'region':22s} {'plate':9s} {'ink':9s} {'ratio':>6s} {'range':>6s}  verdict")
            for region_name, rect in regions.items():
                if rect[0] + rect[2] > image.width or rect[1] + rect[3] > image.height:
                    print(f"   {region_name:22s} -- outside the screenshot, wrong factor? --")
                    failures += 1
                    continue
                result = analyse(image, rect)
                if "error" in result:
                    print(f"   {region_name:22s} {result['error']}")
                    continue
                verdict = "ok" if result["ratio"] >= args.floor else "LOW"
                if result["range"] < 0.08:
                    verdict += " / glyphs invisible"
                if verdict != "ok":
                    failures += 1
                plate = "#%02x%02x%02x" % result["plate"]
                ink = "#%02x%02x%02x" % result["ink"]
                print(f"   {region_name:22s} {plate:9s} {ink:9s} {result['ratio']:6.2f} {result['range']:6.3f}  {verdict}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
