"""Make `sli_ui_toolkit` importable before any page imports it.

Why this exists: W4 moved RVE's pages onto toolkit widgets, so the toolkit is now an **import-time dependency of the
application** - not a measurement-only extra. The runtime venv does not carry it (the toolkit is a separate checkout),
and every measurement until now ran with `PYTHONPATH=<toolkit>/src`, which hid the failure: `./run.sh` without that
variable died on `ModuleNotFoundError: No module named 'sli_ui_toolkit'`.

Resolution order, explicit and loud:

1. **already importable** - the normal case once the toolkit is installed into the runtime (nothing to do);
2. `RVE_TOOLKIT_PATH` - an explicit override, e.g. a different checkout or a wheel's location;
3. a **sibling checkout** next to this repository (`../sli-ui-toolkit/src`, then `../sli_ui_toolkit/src`) - the layout
   this machine has;
4. otherwise: an `ImportError` that says what to install or which variable to set, instead of a bare
   `ModuleNotFoundError` three imports deep.

The sibling fallback is a development convenience, not the shipping answer: a packaged build should have the toolkit
installed, and then step 1 returns immediately.
"""

from __future__ import annotations

import os
import sys

# `src/ui/theme/toolkit_boot.py` -> repo root: four levels, not three (the module sits one package deeper
# since the src/ui grouping).
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _is_toolkit(root: str) -> bool:
    return os.path.isfile(os.path.join(root, "sli_ui_toolkit", "__init__.py"))


def source() -> str | None:
    """Return the directory that provided the toolkit, or `None` when it was already importable."""
    try:
        import sli_ui_toolkit  # noqa: F401
        return None
    except ModuleNotFoundError:
        pass

    candidates = []
    override = os.environ.get("RVE_TOOLKIT_PATH", "").strip()
    if override:
        candidates.append(override)
        candidates.append(os.path.join(override, "src"))
    siblings = os.path.dirname(_REPO)
    for name in ("sli-ui-toolkit", "sli_ui_toolkit"):
        candidates.append(os.path.join(siblings, name, "src"))

    for candidate in candidates:
        if candidate and _is_toolkit(candidate):
            if candidate not in sys.path:
                sys.path.insert(0, candidate)
            return candidate

    raise ImportError(
        "sli_ui_toolkit is not importable and no checkout was found.\n"
        "  fix: install it into this interpreter (pip install <toolkit checkout>), or\n"
        "       set RVE_TOOLKIT_PATH=/path/to/sli-ui-toolkit/src, or\n"
        f"       keep the toolkit next to this repository (looked in {siblings}/sli-ui-toolkit/src)"
    )


#: The toolkit font ROLE the pipeline ribbon's value/sub rows name. A role, not a family: the row says "mono" and
#: this process says which face that is. `UiFont.resolve` treats an unregistered name as a literal family, so a
#: role that was never registered paints the UI face silently - the registration below is what makes the contract real.
MONO_ROLE = "mono"


def ensure() -> str | None:
    """Idempotent alias: call it before the first page import, then register the bundled fonts.

    The font registration lives here because this is the one function every entry point already runs before the theme
    is installed and before any page exists: ``main()`` calls it ahead of ``toolkit_theme.install``, and the live
    harness builds ``MainWindow()`` without ``main()``. Both paths therefore load the bundled face before a widget can
    resolve ``Fira Mono`` to the host's fallback.

    A font problem must not stop the toolkit import, so :func:`bundled_fonts.ensure` reports and returns instead of
    raising; its failure leaves the app on the system face, which is the state it had before the bundle.

    The bundled face is also registered as the toolkit's ``"mono"`` ROLE (2026-12-02). The ribbon's value/sub rows
    name that role instead of spelling ``"Fira Mono"`` at the call site, so the one place the face is chosen stays
    next to the files that ship it; `register_role` validates it (exact match, fixed pitch) and warns once if the host
    cannot answer it.
    """
    source_dir = source()
    # The GLYPH WEIGHT, stated once for the whole process (owner, 2026-12-09: "половина у нас почему-то тоньше, а половина
    # толще"). The app's own set is drawn at 1.0 by `src/ui/theme/icons.py`; the toolkit's 42 glyphs ship at four different
    # weights (38x2, 4x2.6, 2x1.8, 2x1), so a window built from both reads as two families. One number here covers every
    # SVG the toolkit renders, and it is the same number the app's engine uses.
    #
    # AFTER `source()`: that call is what puts the toolkit on `sys.path`, and importing it first imported a stale copy
    # (or nothing), which surfaced far away as `class _ToastManager(ToastManager)` with ToastManager None
    # (measured 2026-12-09 on the owner's start-up).
    from sli_ui_toolkit.ui.services import set_icon_stroke_width

    set_icon_stroke_width(1.0)
    from ..text import bundled_fonts

    families = bundled_fonts.ensure()
    if families:
        from sli_ui_toolkit.ui.managers import UiFont

        UiFont.get_instance().register_role(MONO_ROLE, families[0], require_fixed_pitch=True)
    return source_dir
