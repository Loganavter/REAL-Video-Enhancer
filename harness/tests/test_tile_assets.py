"""The thirty card clips: three authored shapes, two languages, forty frames, and no Cyrillic in EN.

Why this exists. Owner reports of 2026-12-07: the picture never filled its box (the wide set was
240x160 in a 150x82 slot), there was only a Russian set, and the interpolation clip read as a
gentle zoom. ``tools/gen_tile_clips.py`` now writes the clips the widget's own contract
(``src/ui/widgets/tile_preview.py``) declares: wide 240x131 (the deck face's 1.83), square
240x240, small 96x96, 15 fps, 40 frames, per language, under the names
``<name>.<lang>.webp`` / ``<name>_square.<lang>.webp`` / ``<name>_square_small.<lang>.webp``.

This file holds the cheap contract checks - existence, size, frame count, and the language
switch - plus the EN guarantee. It does not judge whether the interpolation clip *reads* as
interpolation: that is an eye on a live card, and it is the supervisor's ``LIVE-PROOF``.

The 2026-12-07 art pass (same day, after the owner saw the first set) changed four things this
file has to follow: the upscale clip is a centre-out reveal, the interpolation clip went back to
the old mockup's one-scene composition (two bare markers, no captions, no trail, 3 fps) and has
no language-bearing string at all, the upscale card lost its "апскейл" title too, and every
remaining caption is a 10 px corner tag instead of a 15 px banner. The language bars move with
that (a smaller caption is a smaller ru/en delta); the two caption-less effects are asserted to
render identically in both languages instead of being excluded silently.

How "the EN render carries no Cyrillic" is asserted, and why it is not an OCR pass. The renderer
has no free-form text path: every caption is a key into ``TEXT[lang]`` in the generator, and the
generator calls ``assert_catalogue()`` before it writes a single byte. That function rejects any
EN entry holding a codepoint from the Cyrillic block (U+0400..U+04FF) and rejects an RU catalogue
that lost its Cyrillic (a silent fallback to English would otherwise turn both sets identical).
This test re-imports the generator and re-runs the same assertion, so the gate lives in the file
that renders the glyphs and cannot drift from a copy written here. Encoding the check as "the EN
catalogue is Cyrillic-free + the only strings that can be drawn are catalogue entries" is exact:
no other string reaches ``ImageDraw.text``.
"""
from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets" / "tiles"
GENERATOR = ROOT / "tools" / "gen_tile_clips.py"

EFFECTS = ("interp", "decomp", "denoise", "deblur", "upscale")
#: Effects whose clips carry no caption at all: their two language renders must be identical.
CAPTIONLESS = ("interp", "upscale")
LANGS = ("ru", "en")
#: suffix -> (width, height): the same three shapes ``tile_preview._family_for_size`` asks for.
SHAPES = {"": (240, 131), "_square": (240, 240), "_square_small": (96, 96)}
FRAMES = 40
FPS = Fraction(15, 1)
#: Frames sampled for the language-difference check: the resting frame, the reduced-motion still
#: (t = 1.3 s), and two points in the second half of the loop.
SAMPLE_FRAMES = (0, 10, 20, 30)
CYRILLIC = re.compile(r"[\u0400-\u04FF]")

CASES = [(effect, suffix, lang) for effect in EFFECTS for suffix in SHAPES for lang in LANGS]


def _path(effect: str, suffix: str, lang: str) -> Path:
    return ASSETS / f"{effect}{suffix}.{lang}.webp"


def _load_generator():
    """Import ``tools/gen_tile_clips.py`` by path (``tools`` is not a package on sys.path)."""
    spec = importlib.util.spec_from_file_location("gen_tile_clips_for_test", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(("effect", "suffix", "lang"), CASES)
def test_every_clip_exists_and_opens_at_its_declared_shape(effect: str, suffix: str, lang: str):
    """Thirty files, each an animated WebP of the declared pixels and loop length."""
    path = _path(effect, suffix, lang)
    assert path.is_file(), f"{path.relative_to(ROOT)} is missing (run python3 tools/gen_tile_clips.py)"
    assert path.stat().st_size > 4096, f"{path.name} is too small to be a clip"
    with Image.open(path) as image:
        assert image.format == "WEBP", f"{path.name} is {image.format}, not WEBP"
        assert image.is_animated, f"{path.name} is a still, not a 40-frame loop"
        assert image.size == SHAPES[suffix], (
            f"{path.name} is {image.size[0]}x{image.size[1]}, declared {SHAPES[suffix][0]}x{SHAPES[suffix][1]}"
        )
        assert image.n_frames == FRAMES, f"{path.name} has {image.n_frames} frames, declared {FRAMES}"
        assert image.info.get("loop") == 0, f"{path.name} does not loop forever"


@pytest.mark.parametrize(
    ("effect", "suffix"),
    [(e, s) for e in EFFECTS if e not in CAPTIONLESS for s in SHAPES],
)
def test_the_language_switch_is_visible(effect: str, suffix: str):
    """Swapping ``ru`` for ``en`` must change pixels, not just the file name.

    The captions are the language carrier (``до``/``после`` -> ``before``/``after``), so every
    sampled frame must differ both on average and in a few strongly-changed pixels (the glyph
    strokes).

    The bars are calibrated to the SMALLEST caption the owner's 2026-12-07 pass left on a card: a
    10 px corner tag (8 px in the 96 px render) instead of the old 15 px banner that covered a
    third of the deck face. The language carrier is therefore a ~40x14 px patch of a 240x240
    frame (measured: every ru/en pair lands at mean >= 0.52/255 with >= 100 strongly-changed
    pixels; a frame with no caption would sit at 0/0), so the gate still separates "switched"
    from "not". The two caption-less effects are pinned byte-for-byte instead, below.
    """
    with Image.open(_path(effect, suffix, "ru")) as ru, Image.open(_path(effect, suffix, "en")) as en:
        for index in SAMPLE_FRAMES:
            ru.seek(index)
            en.seek(index)
            diff = np.asarray(ImageChops.difference(ru.convert("RGB"), en.convert("RGB")), dtype=np.int16)
            mean = float(diff.mean())
            strong = int((diff.max(axis=2) > 40).sum())
            assert mean > 0.35, (
                f"{effect}{suffix} frame {index}: ru and en differ by only {mean:.2f}/255 - the language "
                "switch is invisible"
            )
            assert strong > 60, (
                f"{effect}{suffix} frame {index}: only {strong} pixels change between ru and en"
            )


@pytest.mark.parametrize("effect", CAPTIONLESS)
@pytest.mark.parametrize("suffix", SHAPES)
def test_the_captionless_clips_render_identically_in_both_languages(effect: str, suffix: str):
    """The interpolation and upscale cards carry no language-bearing string, so ru == en bytes.

    The interpolation card lost its captions entirely (owner, 2026-12-07: "лучше убрать эти
    подписи... а также вернуться к старому макету"), and the upscale card lost its "апскейл"
    title ("неизвестно зачем добавлена") - what is left there is the ``x1``/``x2``/``x4`` stage
    badge, a numeral, and the 96 px render keeps no badge at all. If a later edit gives either
    card a language-bearing string, this test fails and the language gate above has to grow the
    effect back.
    """
    ru = _path(effect, suffix, "ru").read_bytes()
    en = _path(effect, suffix, "en").read_bytes()
    assert ru == en, f"{effect}{suffix} differs between ru and en but carries no language-bearing caption"


@pytest.mark.parametrize(("effect", "suffix", "lang"), CASES)
def test_every_clip_animates(effect: str, suffix: str, lang: str):
    """Frame 0 and the still moment must differ: a frozen loop is a still, not a demo."""
    with Image.open(_path(effect, suffix, lang)) as image:
        image.seek(0)
        first = np.asarray(image.convert("RGB"), dtype=np.int16)
        image.seek(20)
        still = np.asarray(image.convert("RGB"), dtype=np.int16)
    assert np.abs(first - still).mean() > 0.5, f"{effect}{suffix}.{lang} does not animate"


def test_the_english_catalogue_cannot_paint_a_cyrillic_glyph():
    """The generator's own language gate, re-run on the imported catalogue.

    ``assert_catalogue()`` is called by the generator before any file is written; this re-runs
    it so a catalogue edit that sneaks a Russian caption into the EN set fails the suite even if
    nobody regenerates the assets.
    """
    module = _load_generator()
    module.assert_catalogue()

    en = module.TEXT["en"]
    assert en, "the EN catalogue is empty"
    for key, value in en.items():
        assert not CYRILLIC.search(value), f"EN catalogue key {key!r} carries Cyrillic: {value!r}"
    ru = module.TEXT["ru"]
    assert any(CYRILLIC.search(value) for value in ru.values()), (
        "the RU catalogue holds no Cyrillic at all; the Russian set would be an English copy"
    )
    # The two sets must actually say different things - a shared caption would be language-blind.
    assert en != ru, "the RU and EN catalogues are identical"


def test_the_declared_loop_is_fifteen_fps():
    """``ffprobe`` reads the encoded timing; 40 frames at 1000/67 ms is 14.93 fps, within 5% of 15.

    The widget steps frames from its own clock, so the exact ms per frame is not load-bearing -
    but a clip encoded at 5 fps would still be wrong, and only the container can say.
    """
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        pytest.skip("ffprobe is not installed; the encoded timing cannot be read")
    path = _path("interp", "", "ru")
    out = subprocess.run(
        [ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames,r_frame_rate", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    stream = json.loads(out)["streams"][0]
    assert int(stream["nb_read_frames"]) == FRAMES, stream
    rate = Fraction(stream["r_frame_rate"])
    assert abs(float(rate) - float(FPS)) / float(FPS) < 0.05, f"{path.name} runs at {float(rate):.2f} fps"


def test_the_generator_is_the_only_thing_that_writes_the_set():
    """The thirty names are declared in the generator, not guessed here: a stray file or a
    renamed shape would leave an orphan the app silently never loads."""
    module = _load_generator()
    declared = {
        f"{effect}{suffix}.{lang}.webp"
        for effect in module.EFFECTS
        for shape, suffix in module.SUFFIX.items()
        for lang in module.LANGS
    }
    on_disk = {p.name for p in ASSETS.glob("*.webp") if p.name.count(".") >= 2}
    # Only the language-suffixed set is this generator's output; the pre-2026-12-07 un-suffixed
    # files stay until the app's mapping moves onto the new names, so they are excluded here.
    assert declared == on_disk, f"extra: {sorted(on_disk - declared)}; missing: {sorted(declared - on_disk)}"
