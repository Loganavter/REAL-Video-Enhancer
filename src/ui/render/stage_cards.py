"""A stage's `on` switch says whether the stage runs in the processing - never what the user may see or touch.

Owner, 2026-12-04: "убери у любых контроллов отключение при невключенной стадии. Вот этот on должен только означать что
апскейл/денойз и т.д. вообще применяется в обработке, а не то будут ли контроллы показаны".

The app used to hide a stage's card while the stage was off and disable the upscale reuse block on top of that, so a
stage looked absent and a disabled zone had no visible reason. Both readings are wrong: the flag is consumed where the
work is built (`MainWindow.getCurrentRenderOptions` drops the model of an unchecked stage), and the controls stay
operable so their stored values can be read back and changed before the stage is switched on.

This module is the ONE place that states the rule, so the entry point and its test cannot drift apart.
"""

from __future__ import annotations

#: (page attribute on ``page_handles``, widget attribute on that page) - every stage's settings card.
STAGE_CARDS = (
    ("general", "interpolationContainer"),
    ("general", "deblurContainer"),
    ("general", "denoiseContainer"),
    ("general", "decompressContainer"),
    ("general", "generalUpscaleContainer"),
    ("general", "qualityPresetContainer"),
    ("advanced", "interpolateContainer_2"),
    ("advanced", "upscaleContainer"),
)


def keep_stage_cards_operable(page_handles) -> tuple[str, ...]:
    """Show and enable every stage card, whatever the stage switches say; return the widget names touched.

    A missing card raises instead of being skipped: a rename must fail here, not silently leave a card gated.
    """
    touched = []
    for page_name, attribute in STAGE_CARDS:
        card = getattr(getattr(page_handles, page_name), attribute)
        card.setVisible(True)
        card.setEnabled(True)
        touched.append(attribute)
    return tuple(touched)
