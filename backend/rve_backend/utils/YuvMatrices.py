"""Canonical H.273 luma-matrix names and coefficients, shared by the YUV packers.

Pure stdlib (no torch / numpy) so every stage - renderer, packers, kernels and tests - can import it
on a minimal interpreter.
"""
from __future__ import annotations

#: Canonical matrix keys and their non-constant-luminance ``(KR, KG, KB)`` coefficients.
LUMA_MATRICES: dict[str, tuple[float, float, float]] = {
    "bt709": (0.2126, 0.7152, 0.0722),
    "bt601": (0.299, 0.587, 0.114),
    "bt2020": (0.2627, 0.6780, 0.0593),
}

#: Accepted source spellings -> canonical key. Comparison ignores case and the separators ``. - _ space``.
_MATRIX_ALIASES = {
    "bt709": "bt709",
    "bt601": "bt601",
    "smpte170m": "bt601",
    "bt470bg": "bt601",
    "bt2020": "bt2020",
    "bt2020nc": "bt2020",
    "bt2020c": "bt2020",
}


def _normalise_key(name: str) -> str:
    return "".join(ch for ch in name.strip().lower() if ch not in " .-_")


def normalize_matrix(name: str | None) -> str | None:
    """Return the canonical matrix key for *name*, or ``None`` when absent or unsupported.

    Accepted names (case-insensitive; ``.``, ``-``, ``_`` and spaces are ignored):

    * ``bt709`` (e.g. ``bt.709``, ``BT709``) -> ``bt709``
    * ``bt601``, ``smpte170m``, ``bt470bg`` -> ``bt601``
    * ``bt2020``, ``bt2020nc``, ``bt2020c`` -> ``bt2020``

    Empty/``None``, H.273 placeholders (``unknown`` / ``unspecified`` / ``reserved`` /
    ``reserved0``) and every other name (``darwin``, ``rgb``, ``smpte240m``, ``fcc``,
    ``bt470m``, ``chroma-derived-nc``, ``ictcp``, ...) return ``None``.
    """
    if not isinstance(name, str):
        return None
    key = _normalise_key(name)
    if not key:
        return None
    return _MATRIX_ALIASES.get(key)


def luma_coefficients(name: str) -> tuple[float, float, float]:
    """Return non-constant-luminance ``(KR, KG, KB)`` for *name*.

    Unknown, empty or placeholder names raise :class:`ValueError` consistently: a packer must never
    silently guess a matrix for a name it does not understand.
    """
    canonical = normalize_matrix(name)
    if canonical is None:
        raise ValueError(
            f"unsupported luma matrix {name!r}; supported: "
            f"{', '.join(LUMA_MATRICES)} (aliases bt601/smpte170m/bt470bg, "
            f"bt2020/bt2020nc/bt2020c)"
        )
    return LUMA_MATRICES[canonical]


__all__ = ["LUMA_MATRICES", "normalize_matrix", "luma_coefficients"]
