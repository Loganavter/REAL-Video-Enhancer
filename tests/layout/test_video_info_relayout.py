"""The video-info pane's blocks are placed in the SAME pass as the content that resizes them.

Reported 2026-12-11, two jumps of a couple of frames each: load a clip with a stage card open, and the pane's blocks
move again right after they painted; add the clip to the queue, and the same happens. Both are one mechanism: a child
becomes visible and the cards under it keep their OLD positions for the paint that follows, because a visibility
change only POSTS a `LayoutRequest` - and a paint was already requested. The ribbon's band had the same shape
(2026-12-10) and is fixed the same way (`_propagate_geometry`).

The assertion is the difference between "the layout is correct after the event loop settles" and "the layout is
correct when the call returns": the first is true even with the bug, because a settle processes the request. So the
geometry is read IMMEDIATELY after the content call, and then again after a settle - the two must agree, and the
immediate one must differ from the state before the call.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

from src.ui.text import i18n
from src.ui.pages.general_settings import GeneralSettingsPage, PipelineFacts, PipelineStage  # noqa: E402

#: The clip block's values, keyed by the catalogue labels - the same shape `REAL-Video-Enhancer.py` hands over.
CLIP = {
    "FPS:": ("24.0", "24.0"),
    "Resolution:": ("1440x1080", "2880x2160"),
    "Frame Count:": ("9752", "9752"),
    "Encoder:": ("hevc", "x265_nvenc"),
    "Container:": ("mov", "mkv"),
    "Color Space:": ("bt709", "bt709"),
    "Pixel Format:": ("yuv420p", "yuv420p10le"),
    "Is HDR:": ("False", "False"),
    "Bit Depth:": ("10 bit", "10 bit"),
}

#: The plan the pane paints while a stage card is open - the context the report names.
PLAN = PipelineFacts(
    stages=(
        PipelineStage("Interpolate", True, "", 2),
        PipelineStage("Decompress", False),
        PipelineStage("Denoise", True, "drunet_color.pth"),
        PipelineStage("Deblur", False),
        PipelineStage("Upscale", True, "2x-Futsuu-Anime(1).pth", 2),
    ),
    backend="tensorrt",
    preset="Fast",
    reuse=True,
    by_cel=True,
)


def _settle(qapp, rounds: int = 10) -> None:
    for _ in range(rounds):
        qapp.processEvents()


@pytest.fixture()
def page(qapp):
    """A real General Settings page, shown and settled, with a plan in its pane (a stage card open)."""
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme
    from sli_ui_toolkit.ui.managers.ui_scale import UiScale

    before = i18n.current_language()
    i18n.configure_i18n("en")
    UiScale.get_instance().set_factor(1.0)
    toolkit_boot.ensure()
    toolkit_theme.install(qapp)
    built = GeneralSettingsPage()
    root = built.build()
    i18n.install(root)
    root.resize(900, 1200)
    root.show()
    built._test_root = root
    _settle(qapp)
    built.set_pipeline(PLAN)
    _settle(qapp)
    yield built
    i18n.emit_language_changed(before)
    i18n.configure_i18n(before)


def _queue_card_top(page) -> int:
    """The queue card's y in the pane - the number the jump moves."""
    return int(page.infoQueueCard.geometry().top())


def test_loading_a_clip_places_the_cards_below_the_facts_in_the_same_pass(page, qapp):
    """No clip -> clip: the facts block appears and the run/queue cards move down NOW, not on the next paint.

    Breaks it: `set_video_info` without `_propagate_geometry` - the geometry read right after the call is the OLD one,
    the settle then moves it, and the eye sees the pane jump one or two frames after the load.
    """
    _settle(qapp)
    before = _queue_card_top(page)

    page.set_video_info(dict(CLIP))
    immediate = _queue_card_top(page)
    _settle(qapp)
    settled = _queue_card_top(page)

    assert settled != before, (
        "the clip block did not move the cards at all: this test would pass for the wrong reason")
    assert immediate == settled, (
        f"the queue card stood at y={immediate} right after the load and at y={settled} after a settle: "
        f"the pane paints the old placement for a frame and then jumps")


def test_forgetting_the_clip_places_the_cards_back_in_the_same_pass(page, qapp):
    """The other direction: the clip block goes, and the cards under it must be back at once."""
    page.set_video_info(dict(CLIP))
    _settle(qapp)
    with_clip = _queue_card_top(page)

    page.set_video_info(None)
    immediate = _queue_card_top(page)
    _settle(qapp)
    settled = _queue_card_top(page)

    assert settled != with_clip, "the clip block did not collapse: this test would pass for the wrong reason"
    assert immediate == settled, (
        f"the queue card stood at y={immediate} right after the clear and at y={settled} after a settle")


def test_the_first_queue_row_places_the_card_in_the_same_pass(page, qapp):
    """Empty queue -> one job: the row area replaces the empty sentence, and the card's height moves NOW.

    Breaks it: `set_queue_preview_names` without the propagation - the table's rows appear a frame later, which is the
    second jump the owner reported right after "Add to Render Queue".
    """
    page.set_video_info(dict(CLIP))
    page.set_queue_preview_names([])
    _settle(qapp)
    empty_height = int(page.infoQueueCard.height())

    page.set_queue_preview_names(["/in/clip.mov"])
    immediate = int(page.infoQueueCard.height())
    _settle(qapp)
    settled = int(page.infoQueueCard.height())

    assert settled != empty_height, (
        "a job row did not change the card's height: this test would pass for the wrong reason")
    assert immediate == settled, (
        f"the card was {immediate} px tall right after the row arrived and {settled} px after a settle: "
        f"the row area paints into the old box for a frame")


def test_the_queue_card_keeps_its_place_when_the_plan_reflows(page, qapp):
    """A ribbon reflow (a narrow column, another band) must also leave the cards below it placed, not moved later.

    The ribbon half of this is `a759cb75`; this pins that the SAME pass leaves the queue card at its final y, so a
    stage card opening or closing cannot reintroduce the jump through the ribbon path.
    """
    page.set_video_info(dict(CLIP))
    page.set_queue_preview_names(["/in/clip.mov"])
    _settle(qapp)
    before = _queue_card_top(page)

    page._rebuild_ribbon(1)                     # the narrowest arrangement: every stage on its own band
    immediate = _queue_card_top(page)
    _settle(qapp)
    settled = _queue_card_top(page)

    assert immediate == settled, (
        f"after a ribbon rebuild the queue card stood at y={immediate} and settled at y={settled}")
    assert settled != before, "the rebuild did not move the card: this test would pass for the wrong reason"
