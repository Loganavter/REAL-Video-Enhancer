"""RVE's interface language: English plus ONE translated language (Russian), on the toolkit's runtime.

Translations live in toolkit-native JSON packs under `i18n_packs/{en,ru}/**.json`: nested objects, semantic dotted
keys (`ui.rve_settings.label_language`), with `en` as the reference pack and `ru` mirroring its key set. The toolkit's
`TranslationManager` discovers and loads the packs; this module is the small facade the rest of the tree calls
(`translate`, `tr`, `trf`, `tooltip`, `configure_i18n`, `emit_language_changed`, `bind_page`, `install`).

* **Lookup.** `translate(key, language)` resolves a dotted key through the requested locale's pack and falls back to
  the English pack when a translation is missing or empty; a miss returns the key unchanged, so a gap stays visible on
  screen rather than blanking a label. There is no Qt `QTranslator` and no source-string table.
* **The toolkit's side.** `configure_i18n` registers `PACK_ROOT`, this module's `translator` callable and
  `current_language` as the toolkit backend, so `sli_ui_toolkit.tr()` and the `translatable_*` widgets share the same
  packs and switch signal. `emit_language_changed` fans `retranslate(lang)` out to every bound page.
* **The page pass.** The page pass needs a QObject to walk, and RVE's `retranslate()` methods live on plain builder
  classes (`ProcPagePage`, `SettingsPagePage`, …), which no `findChildren()` can see: installing on the real window
  without `bind_page()` covers nothing at all (measured 2026-11-24: `install_translator(window, …)` returns, no page is
  touched). `bind_page(page, root)` parents a small relay to the page's root widget; the relay is the QObject with a
  `retranslate(lang)` method, and it forwards the language to the page. One `install(window)` at the end of
  `MainWindowShell.build` then covers every relay in the window (and any child added later, the toolkit installs a
  `ChildAdded` watcher).

Language state: `src.ui.settings.settings_store.Settings` owns the `language` key and its validator; this module caches
the current language and re-emits it to the toolkit.

Ordering: `configure_i18n(language=…)` must run BEFORE `MainWindowShell.build`, so the very first paint is already in
the chosen language rather than repainting into it.
"""

from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import QObject

import sli_ui_toolkit.i18n as _toolkit_i18n
from sli_ui_toolkit.i18n import (
    configure_i18n as _configure_toolkit_i18n,
    emit_language_changed as _toolkit_emit_language_changed,
    install_translator,
)

from ..settings.settings_store import DEFAULT_LANGUAGE, SUPPORTED_LANGUAGES, validate_language

#: The interface languages the app ships. The tuple itself lives in `settings_store` (the settings owner, importable
#: without PySide6); this is the public name the UI reads.
LANGUAGES = SUPPORTED_LANGUAGES

#: Display names are endonyms on purpose: a user looking for Russian should not have to read the current language to
#: find it, and these are names, not translations of names.
LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "ru": "Русский",
}

#: The toolkit's JSON pack root: nested JSON files per language (`en/ui/rve_settings.json`,
#: `ru/ui/rve_settings.json`) with semantic dotted keys. This directory is the single catalogue; `en` is the reference
#: pack and `ru` mirrors its key set.
PACK_ROOT = Path(__file__).resolve().parent / "i18n_packs"

#: The language in force. Cached here because `configure_i18n` runs before any widget exists and because the toolkit
#: asks `current_language` for its provider on each lookup.
_current_language: str = DEFAULT_LANGUAGE

#: True once the toolkit backend is in place. The window user calls `ensure_configured()`; `main()` calls it first so
#: the very first paint is already translated.
_configured: bool = False


def language_name(code: str | None) -> str:
    """The language's own name, or the code when it is not one of ours."""
    normalised = validate_language(code)
    return LANGUAGE_NAMES.get(normalised, normalised)


def current_language() -> str:
    """The language in force (also the toolkit's `language_provider`)."""
    return _current_language


def _pack_translation(text: str, language: str) -> str | None:
    """Resolve a semantic dotted key through the toolkit's JSON pack, or return None when it is absent/empty.

    The toolkit's `TranslationManager` owns JSON discovery and nested lookup; this facade never parses pack files
    itself. A miss returns the requested key unchanged (the toolkit's contract), which is how we distinguish a miss
    from a real translation.
    """
    manager = getattr(_toolkit_i18n, "_manager", None)
    if manager is None:
        return None
    if getattr(manager, "_i18n_root", None) is None:
        manager.set_i18n_root(PACK_ROOT)
    pack = manager.ensure_loaded(language)
    value = manager.get_from(pack, text)
    if isinstance(value, str) and value != text and value.strip():
        return value
    return None


def translate(text: str, language: str | None = None) -> str:
    """`text` in `language` (default: the language in force); the key itself when the lookup misses.

    A semantic dotted key resolves through the toolkit's JSON packs under `PACK_ROOT`: the requested locale first
    (with the toolkit merging the English reference pack underneath), then an explicit English-pack fallback when the
    requested value is missing or empty. A missing or empty value falls back to `text` - the same rule as a missing
    language, so a half-filled catalogue can never blank a label.
    """
    lang = validate_language(language or _current_language)
    translated = _pack_translation(text, lang)
    if translated is not None:
        return translated
    if lang != DEFAULT_LANGUAGE:
        translated = _pack_translation(text, DEFAULT_LANGUAGE)
        if translated is not None:
            return translated
    return text


def trf(text: str, **fields) -> str:
    """Translate a TEMPLATE and fill its `{name}` placeholders.

    A message built at call time (a count, a list of file names) cannot be catalogued as one string - the text differs
    on every press - so the catalogue holds the TEMPLATE and the call site fills it. A missing key falls back to the
    English template, the same supported state as a missing label; a template whose fields do not match falls back to
    the English one rather than raising inside a notification.
    """
    template = translate(text)
    try:
        return template.format(**fields)
    except (KeyError, IndexError, ValueError):
        try:
            return text.format(**fields)
        except (KeyError, IndexError, ValueError):
            return text


def translator(key: str, language: str | None = None) -> str:
    """The `(key, language) -> text` callable the toolkit's `configure_i18n` expects."""
    return translate(key, language)


def tr(text: str) -> str:
    """Translate `text` in the language in force. For code that builds a string at call time (a prefix, a message
    composed outside a `retranslate()` pass)."""
    return translate(text)


def configure_i18n(language: str | None = None, *, application=None) -> str:
    """Register the toolkit backend for the JSON packs and select `language`.

    Safe to call more than once: later calls only select a language. Returns the language actually selected (unknown
    values are coerced to `en`). `application` is accepted for caller compatibility; the JSON-pack backend needs no
    Qt translator installation.
    """
    global _current_language, _configured

    _current_language = validate_language(language)

    # The toolkit shares the packs: `sli_ui_toolkit.tr(key)` and toolkit widgets bound with `translatable_*` resolve
    # through the same callable, and the provider makes the toolkit read OUR language rather than its own tracker.
    _configure_toolkit_i18n(
        i18n_root=PACK_ROOT,
        translator=translator,
        language_provider=current_language,
    )

    _configured = True
    return _current_language


def is_configured() -> bool:
    """Whether the toolkit backend is in place (`ensure_configured`'s guard)."""
    return _configured


def configure_from_settings(application=None) -> str:
    """Configure the language `settings.txt` stores - the window user's entry point."""
    from ..settings.settings_store import Settings

    return configure_i18n(Settings().settings.get("language"), application=application)


def ensure_configured(application=None) -> str:
    """Configure from `settings.txt` once; later calls keep the language in force.

    Every entry point that builds the window calls this: `main()` first, so the first paint is already translated,
    and the shell itself as the guarantee for owners that never run `main()`. That second call is not decoration -
    the live harness builds `MainWindow` directly, and without it a live instance ignored `settings.txt` and the
    first language switch answered `i18n root not configured` (measured on a lease, 2026-11-24).
    """
    if _configured:
        return _current_language
    return configure_from_settings(application=application)


#: The markup a tooltip is built with. The toolkit paints these labels itself, so the shape is RVE's, not Qt's: a bold
#: title line and one paragraph per bullet. It lives HERE so a tooltip is code + translated parts, never a translated
#: HTML document (a document-as-key breaks on any whitespace edit and silently falls back to English).
_TOOLTIP_TITLE = '<p><span style=" font-weight:700;">{}</span></p>'
_TOOLTIP_LINE = "<p>{}</p>"


def _rich(text: str) -> str:
    """A tooltip line with `**bold**` and `__underline__` markers rendered as spans.

    The markers exist so a translator writes plain text with two punctuation marks instead of HTML; the markup stays in
    this module, where a wrong tag is a code bug and not a silent fallback.
    """
    escaped = (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    escaped = re.sub(r"\*\*(.+?)\*\*", r'<span style=" font-weight:700;">\1</span>', escaped)
    escaped = re.sub(r"__(.+?)__", r'<span style=" text-decoration: underline;">\1</span>', escaped)
    return escaped


def tooltip(title: str, *lines: str) -> str:
    """A tooltip document assembled from catalogue parts: the title and each line are translated separately.

    Replaces the old shape, where the WHOLE `<html>…</html>` string was the catalogue key: 27 such keys could not be
    translated without putting markup in a translator's hands, and any markup edit made the key miss. Call sites pass
    semantic dotted pack keys; the markup is fixed here and a switch rebuilds the document.
    """
    parts = [_TOOLTIP_TITLE.format(_rich(tr(title)))]
    parts.extend(_TOOLTIP_LINE.format(_rich(tr(line))) for line in lines if line)
    return "<html><head/><body>" + "".join(parts) + "</body></html>"


def emit_language_changed(language: str | None) -> str:
    """Switch the interface language now: select it, then let the toolkit fan `retranslate(lang)` out.

    Every page that restates its strings in `retranslate()` follows the toolkit signal; lookups read the cached
    language directly. Persisting the choice is the caller's job (`src/ui/settings/settings_store.py` owns the
    `language` key).
    """
    global _current_language

    _current_language = validate_language(language)
    _toolkit_emit_language_changed(_current_language)
    return _current_language


class _PageRelay(QObject):
    """A QObject child of a page root that forwards `retranslate(lang)` to its builder.

    The relay exists because the toolkit walks QObjects: the pages are plain classes, so without a QObject in the
    subtree the install has nothing to call and a switch silently does nothing.
    """

    def __init__(self, page, parent: QObject):
        super().__init__(parent)
        self._page = page

    def retranslate(self, language: str | None = None) -> None:
        self._page.retranslate(language)


def bind_page(page, root: QObject) -> _PageRelay:
    """Make `page.retranslate(lang)` reachable from the toolkit's subtree walk.

    Call at the end of the page's `build()`, with the widget the page returned. Binding does not install anything by
    itself: `install(root)` on the containing window (or the page root, in a test) covers every relay under it.
    """
    relay = _PageRelay(page, root)
    # Keep the relay reachable from the page too: Qt owns it through its parent, the attribute makes the ownership
    # readable from the page and keeps a stale relay from being re-created on a rebuild.
    page._i18n_relay = relay
    return relay


def install(root: QObject) -> None:
    """Cover `root` and its current/future descendants with the translator.

    One call per window (the shell does it at the end of `build`) - the toolkit then calls `retranslate(lang)` on every
    relay under it on each switch. Tests that build a single page call this on that page's root.
    """
    install_translator(root, translator)
