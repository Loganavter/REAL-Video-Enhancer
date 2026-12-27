"""Deterministic i18n gate for RVE's production UI code.

The app uses an *English-source-key* adapter (`src/ui/text/i18n.py`): the English text is the key, the Russian
table maps it, and a missing key falls back to English. This module is the static half of the gate:

* a semantic AST scanner over production UI code (widget text setters, toolkit constructors, app dialogs/toasts,
  painted text, app text-bearing dataclasses) that flags raw prose literals and f-strings;
* a catalogue pass over ``TRANSLATIONS["ru"]`` (missing static keys, placeholder parity, empty values, duplicate
  source keys, markup in translated prose) plus a few known dynamic translation domains (run-state words, encoder
  speed rungs and tune labels as catalogue keys);
* a nested toolkit JSON pack pass over ``src/ui/text/i18n_packs/{en,ru}/**.json`` (dotted keys, en/ru parity,
  empty values, duplicates within a locale, fail-closed malformed JSON) whose keys join missing-key resolution;
* a baseline ratchet stored in ``src/devtools/i18n_allowlist.txt``. Current debt is accepted by per-rule/per-file
  counts; missing keys and other catalogue findings are accepted only as explicit entries with a reason. New raw
  sites, new missing keys or a baseline count increase fail.

Usage (from the repository root)::

    python3 src/devtools/check_rve_translations.py --check
    python3 src/devtools/check_rve_translations.py --report
    python3 src/devtools/check_rve_translations.py --report --json
    python3 src/devtools/check_rve_translations.py --write-baseline --reason "why the baseline moved"

Exit codes: 0 = gate passed / report printed; 1 = gate violations; 2 = CLI/allowlist usage error; 3 = scan error
(no files or no sinks found, missing catalogue) - a silent empty scan is an error, never a pass.

Suppression comments: ``# i18n-ok: <reason>`` on the sink/literal line, or ``# i18n-ignore-next-line: <reason>`` on
the line before it. The reason must be non-empty; an empty reason is itself a finding.

Coverage boundary (documented and pinned by tests): the scanner resolves statically known string expressions through
module/local simple assignments, tuple unpacking, tuple/list/dict literal subscripts, f-string expressions,
``.format(...)``/``%`` arguments and conditional ``or`` defaults. It does NOT resolve arbitrary runtime data, loops
over dynamic containers, attribute state written in another method, or helper returns outside the explicit semantic
helper/table registry above; those are covered by the runtime switch test where they surface on the real shell.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import string
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

# --------------------------------------------------------------------------------------------------------------------
# Rules and data shapes
# --------------------------------------------------------------------------------------------------------------------

RULE_RAW_SINK = "raw-sink"
RULE_RAW_BINDING = "raw-binding"
RULE_RAW_HELPER = "raw-helper"
RULE_MISSING_KEY = "missing-key"
RULE_DOMAIN_KEY = "domain-key"
RULE_PLACEHOLDER_MISMATCH = "placeholder-mismatch"
RULE_EMPTY_TRANSLATION = "empty-translation"
RULE_DUPLICATE_KEY = "duplicate-key"
RULE_MARKUP = "markup"
RULE_SUPPRESSION_NO_REASON = "suppression-no-reason"
RULE_PACK_MISSING_KEY = "pack-missing-key"
RULE_PACK_EXTRA_KEY = "pack-extra-key"
RULE_PACK_EMPTY_VALUE = "pack-empty-value"
RULE_PACK_DUPLICATE_KEY = "pack-duplicate-key"

BASELINE_RULES = frozenset({RULE_RAW_SINK, RULE_RAW_BINDING, RULE_RAW_HELPER})
ALL_RULES = frozenset({
    RULE_RAW_SINK, RULE_RAW_BINDING, RULE_RAW_HELPER, RULE_MISSING_KEY, RULE_DOMAIN_KEY,
    RULE_PLACEHOLDER_MISMATCH, RULE_EMPTY_TRANSLATION, RULE_DUPLICATE_KEY, RULE_MARKUP,
    RULE_SUPPRESSION_NO_REASON, RULE_PACK_MISSING_KEY, RULE_PACK_EXTRA_KEY,
    RULE_PACK_EMPTY_VALUE, RULE_PACK_DUPLICATE_KEY,
})

#: Semantic annotation for user-visible string helpers (audit A4): these functions build UI sentences/return values
#: that flow into widgets/toasts/popups through variables or helper calls, so their bodies are scanned for raw prose.
#: Other helpers in the same files return commands, paths, numbers or log text and are deliberately NOT in this table.
HELPER_FUNCTIONS: dict[str, tuple[str, ...]] = {
    "src/render_jobs.py": ("failure_reason", "state_text"),
    "src/ui/render/render_jobs.py": ("missing_input", "queue_tooltip"),
    "src/ui/render/render_failure.py": ("describe_exit", "describe_failure"),
    "src/ui/use_cases/startup.py": ("_format_yes_no", "format_system_report"),
}
#: Prefix-matched helper families in a file (queue_properties' format_* helpers return UI row values; the numeric/unit
#: ones are filtered by the same prose shape classifier, e.g. format_boolean's Yes/No is prose while "bit"/"Hz" is not).
HELPER_FUNCTION_PREFIXES: dict[str, tuple[str, ...]] = {
    "src/ui/dialogs/queue_properties.py": ("format_",),
}
#: Module-level text tables whose string values are rendered in the UI (signal explanations, hover phrases, headings).
HELPER_TEXT_TABLES: dict[str, tuple[str, ...]] = {
    "src/render_jobs.py": ("_SIGNAL_HOVER", "_KILLED_HEAD", "_CODE_HEAD"),
    "src/ui/render/render_failure.py": ("_SIGNAL_WHY",),
}
#: Model display-name catalogue dicts: their KEYS are the combo labels shown to the user (audit A2/A4 ModelHandler).
MODEL_LABEL_TABLE_SUFFIXES: dict[str, tuple[str, ...]] = {
    "src/models/ModelHandler.py": ("Models",),
}

#: Product name and endonyms are proper names, not prose to translate.
PROPER_NAMES = frozenset({
    "REAL Video Enhancer",
    "English",
    "Русский",
})

#: Units, format tokens and technical words that are deliberately not translated. Kept narrow: a prose sentence
#: is only exempt when every alphabetic word in it is a known technical token or a number/unit/symbol.
TECHNICAL_TOKENS = frozenset({
    "FPS", "fps", "px", "ms", "ms/frame", "bit", "Hz", "kHz", "b/s", "kb/s", "Mb/s", "MB", "GB", "TB",
    "CUDA", "ROCm", "rocm", "xpu", "DirectML", "NCNN", "ncnn", "PyTorch", "pytorch", "TensorRT", "tensorrt",
    "mkv", "mp4", "mov", "webm", "avi", "flac", "aac", "opus", "srt", "ass", "vtt",
    "yuv420p", "yuv422p", "yuv444p", "yuv420p10le", "yuv422p10le", "yuv444p10le", "p010le", "nv12",
    "libx264", "libx265", "libvpx-vp9", "libsvtav1", "h264_nvenc", "hevc_nvenc", "av1_nvenc",
    "h264_vaapi", "hevc_vaapi", "av1_vaapi", "h264_qsv", "hevc_qsv", "av1_qsv", "h264_amf", "hevc_amf", "av1_amf",
    "ffmpeg", "FFMpeg", "ffprobe", "FFProbe", "VCRedist", "Python", "None",
})

_UNIT_WORDS = frozenset({
    "fps", "px", "ms", "bit", "hz", "khz", "b", "kb", "mb", "gb", "tb", "s", "m", "hr", "frame", "frames",
    "px/frame", "ms/frame", "kb/s", "mb/s", "b/s", "x", "×",
})

_PATH_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|/|\.\.?/|~/|qrc:|:/|https?://|www\.|mailto:)[^\s]*$")
_FILE_NAME_RE = re.compile(r"^[A-Za-z0-9_.+-]+\.(?:svg|png|ico|qss|json|txt|py|exe|bin|param|pth|onnx|mp4|mkv|avi|mov|webm|safetensors)$")
_URL_RE = re.compile(r"^(?:https?://|www\.|mailto:)\S+$")
_FLAG_RE = re.compile(r"^--?[A-Za-z0-9][A-Za-z0-9_-]*$")
_ENV_RE = re.compile(r"^[A-Z][A-Z0-9]*_[A-Z0-9_]+$")
_IDENT_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_TECH_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.+:/#-]*[0-9_.+:/#-][A-Za-z0-9_.+:/#-]*$")
_MARKUP_RE = re.compile(r"</?[A-Za-z][^>]*>")
_NUMERIC_RE = re.compile(r"^[\d\s.,:%+\-×/()]*$")
_PERCENT_FORMAT_RE = re.compile(r"^(?:%[sdifrxXeEgGc%]|[\s.,:;!?()\-])+$")


def _strip_punct(token: str) -> str:
    return token.strip("\"'`.,;:!?()[]{}<>—–-—…·«»")


def _is_prose_text(text: str) -> bool:
    """True when ``text`` looks like human prose rather than a path, unit, flag, identifier or technical token."""
    if not text or not text.strip():
        return False
    stripped = text.strip()
    if stripped in PROPER_NAMES:
        return False
    if _NUMERIC_RE.match(stripped):
        return False
    if _PERCENT_FORMAT_RE.match(stripped):
        return False
    if _URL_RE.match(stripped) or _PATH_RE.match(stripped) or _FILE_NAME_RE.match(stripped):
        return False
    if _FLAG_RE.match(stripped) or _ENV_RE.match(stripped):
        return False
    if stripped in TECHNICAL_TOKENS:
        return False
    # A format string with no letters (e.g. "%s%%" or "{n}%") is data.
    letters = re.sub(r"\{[^{}]*\}", "", stripped)
    if not re.search(r"[A-Za-zА-Яа-яЁё]", letters):
        return False
    tokens = [tok for tok in re.split(r"\s+", stripped) if tok]
    if len(tokens) == 1:
        token = _strip_punct(tokens[0])
        if not token:
            return False
        if token in TECHNICAL_TOKENS or token.lower() in _UNIT_WORDS:
            return False
        if _IDENT_RE.match(token):
            # A lowercase single word is a settings key/identifier, UNLESS it carries surrounding whitespace:
            # fragments like " ago", " at ", " elapsed" are UI prose parts, not keys.
            if text != stripped:
                return True
            return False
        if _TECH_TOKEN_RE.match(token):
            return False
        if _FLAG_RE.match(token):
            return False
        return True
    # Multiple tokens: drop tokens that are numbers, units, technical identifiers, or punctuation-only.
    for tok in tokens:
        token = _strip_punct(tok)
        if not token:
            continue
        if not re.search(r"[A-Za-zА-Яа-яЁё]", token):
            continue
        if token in TECHNICAL_TOKENS or token.lower() in _UNIT_WORDS:
            continue
        if _TECH_TOKEN_RE.match(token):
            continue
        if _FLAG_RE.match(token):
            continue
        # An alphabetic word remains: prose.
        return True
    # A padded, colon-terminated label ("  TensorRT:", "  Python:") is a UI label even when its word is a
    # technical name; bare tokens ("TensorRT") remain data.
    if text != stripped and stripped.endswith(":") and re.search(r"[A-Za-z]", stripped):
        return True
    return False


def _has_prose(text: str) -> bool:
    """Whole-string prose check used for raw literals and reconstructed templates."""
    return _is_prose_text(text)


def placeholders(text: str) -> set[str]:
    """Named ``{field}`` placeholders in a Python format string (format specs/conversions stripped)."""
    found: set[str] = set()
    try:
        parsed = list(string.Formatter().parse(text))
    except ValueError:
        return found
    for _literal, field_name, _spec, _conversion in parsed:
        if field_name is None:
            continue
        name = re.split(r"[.\[!:]", field_name)[0]
        if name:
            found.add(name)
    return found


# --------------------------------------------------------------------------------------------------------------------
# Findings and catalogue
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Finding:
    rule: str
    path: str
    line: int
    col: int
    subject: str
    snippet: str
    call_line: int = 0
    detail: str = ""


@dataclass
class Catalogue:
    path: str
    keys: dict[str, str] = field(default_factory=dict)
    key_lines: dict[str, int] = field(default_factory=dict)
    duplicates: list[tuple[str, int, int]] = field(default_factory=list)
    legacy_keys: dict[str, str] = field(default_factory=dict)
    pack_keys: dict[str, str] = field(default_factory=dict)
    pack_findings: list[Finding] = field(default_factory=list)

    def has_key(self, key: str) -> bool:
        """True when *key* resolves in either the legacy RU table or the JSON packs."""
        return key in self.keys or key in self.pack_keys


def _catalogue_path(root: Path) -> Path:
    return root / "src" / "ui" / "text" / "i18n.py"


#: Toolkit JSON pack root relative to the repo root, mirrored by `src/ui/text/i18n.py::PACK_ROOT`.
_PACK_ROOT_REL = "src/ui/text/i18n_packs"
_PACK_LOCALES = ("en", "ru")


class _JsonObject(list):
    """Marker list of ``(key, value)`` pairs so JSON objects are distinguishable from JSON arrays."""


@dataclass(frozen=True)
class _PackEntry:
    value: str
    rel: str
    line: int


def _json_key_line(text: str, key: str) -> int:
    needle = json.dumps(key, ensure_ascii=False)
    for index, line in enumerate(text.splitlines(), 1):
        if needle in line:
            return index
    return 1


def _flatten_pack_object(
    obj: _JsonObject,
    prefix: str,
    rel: str,
    text: str,
    entries: list[tuple[str, _PackEntry]],
    local_duplicates: list[tuple[str, str]],
) -> None:
    seen: set[str] = set()
    for key, value in obj:
        path = f"{prefix}.{key}" if prefix else key
        if key in seen:
            local_duplicates.append((path, f"duplicate key {path!r} inside {rel}"))
        seen.add(key)
        if isinstance(value, _JsonObject):
            _flatten_pack_object(value, path, rel, text, entries, local_duplicates)
        elif isinstance(value, str):
            entries.append((path, _PackEntry(value, rel, _json_key_line(text, key))))
        else:
            raise ScanError(
                f"malformed JSON pack {rel}: value for {path!r} must be a string or nested object"
            )


def _read_pack_file(path: Path, rel: str) -> tuple[list[tuple[str, _PackEntry]], list[tuple[str, str]]]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ScanError(f"cannot read JSON pack {rel}: {exc}") from exc
    try:
        parsed = json.loads(text, object_pairs_hook=_JsonObject)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ScanError(f"malformed JSON pack {rel}: {exc}") from exc
    if not isinstance(parsed, _JsonObject):
        raise ScanError(f"malformed JSON pack {rel}: root must be a JSON object")
    entries: list[tuple[str, _PackEntry]] = []
    duplicates: list[tuple[str, str]] = []
    _flatten_pack_object(parsed, "", rel, text, entries, duplicates)
    return entries, duplicates


def load_packs(root: Path) -> tuple[dict[str, str], list[Finding]]:
    """Load and validate the nested toolkit JSON packs under ``i18n_packs/{en,ru}``.

    Returns ``(pack_keys, findings)`` where ``pack_keys`` is the union of dotted keys (RU values preferred for the
    runtime catalogue view) and findings cover en/ru key parity, empty values and duplicate dotted keys within a
    locale (same file or across files). Missing pack directories are tolerated for synthetic scanner fixtures; any
    existing pack file that is malformed fails closed with ``ScanError``.
    """
    base = root / _PACK_ROOT_REL
    if not base.is_dir():
        return {}, []

    findings: list[Finding] = []
    seen_findings: set[tuple[str, str, str]] = set()

    def emit(rule: str, rel: str, line: int, subject: str, snippet: str, detail: str = "") -> None:
        key = (rule, rel, subject)
        if key in seen_findings:
            return
        seen_findings.add(key)
        findings.append(Finding(rule, rel, line, 0, subject, snippet, detail=detail))

    locale_entries: dict[str, dict[str, _PackEntry]] = {locale: {} for locale in _PACK_LOCALES}
    for locale in _PACK_LOCALES:
        lang_dir = base / locale
        if not lang_dir.is_dir():
            continue
        for file_path in sorted(lang_dir.rglob("*.json")):
            rel = file_path.relative_to(root).as_posix()
            entries, local_duplicates = _read_pack_file(file_path, rel)
            for subject_key, detail in local_duplicates:
                emit(
                    RULE_PACK_DUPLICATE_KEY, rel, 1, subject_key,
                    f'duplicate pack key "{subject_key}" in {rel}', detail=detail,
                )
            for dotted_key, entry in entries:
                previous = locale_entries[locale].get(dotted_key)
                if previous is not None:
                    emit(
                        RULE_PACK_DUPLICATE_KEY, entry.rel, entry.line, dotted_key,
                        f'duplicate {locale} pack key "{dotted_key}" (first in {previous.rel}:{previous.line})',
                        detail=f"first in {previous.rel}:{previous.line}",
                    )
                    continue
                locale_entries[locale][dotted_key] = entry

    en_entries = locale_entries["en"]
    ru_entries = locale_entries["ru"]

    for dotted_key in sorted(set(en_entries) - set(ru_entries)):
        entry = en_entries[dotted_key]
        emit(
            RULE_PACK_MISSING_KEY, entry.rel, entry.line, dotted_key,
            f'en pack key "{dotted_key}" is missing from ru pack',
            detail="en -> ru",
        )
    for dotted_key in sorted(set(ru_entries) - set(en_entries)):
        entry = ru_entries[dotted_key]
        emit(
            RULE_PACK_EXTRA_KEY, entry.rel, entry.line, dotted_key,
            f'ru pack key "{dotted_key}" is not present in en pack',
            detail="ru not in en",
        )
    for locale, entries in (("en", en_entries), ("ru", ru_entries)):
        for dotted_key, entry in sorted(entries.items()):
            if not entry.value.strip():
                emit(
                    RULE_PACK_EMPTY_VALUE, entry.rel, entry.line, dotted_key,
                    f'empty {locale} pack value for "{dotted_key}"',
                    detail=locale,
                )

    pack_keys: dict[str, str] = {}
    for dotted_key in sorted(set(en_entries) | set(ru_entries)):
        if dotted_key in ru_entries:
            pack_keys[dotted_key] = ru_entries[dotted_key].value
        else:
            pack_keys[dotted_key] = en_entries[dotted_key].value
    return pack_keys, findings


#: Static RU catalogue domain modules merged after the base literal, in deterministic order. Missing files are
#: tolerated (synthetic scanner fixtures only create i18n.py); an existing file must expose a literal ``RU`` dict.
_RU_DOMAIN_MODULES = (
    "src/ui/text/ru_queue.py",
    "src/ui/text/ru_shell.py",
    "src/ui/text/ru_downloads.py",
    "src/ui/text/ru_settings.py",
)


def _merge_ru_module(root: Path, rel_path: str, catalogue: Catalogue) -> None:
    """AST-parse one domain module's ``RU`` dict into ``catalogue`` (fail closed on a malformed literal)."""
    path = root / rel_path
    if not path.is_file():
        return
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError) as exc:
        raise ScanError(f"cannot parse RU catalogue module {rel_path}: {exc}") from exc
    ru_node = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "RU" for t in node.targets):
                ru_node = node.value
                break
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "RU":
            ru_node = node.value
            break
    if not isinstance(ru_node, ast.Dict):
        raise ScanError(f"RU table not found in {rel_path}")
    for k_node, v_node in zip(ru_node.keys, ru_node.values):
        if not (isinstance(k_node, ast.Constant) and isinstance(k_node.value, str)):
            line = getattr(k_node if k_node is not None else v_node, "lineno", 1)
            raise ScanError(f"{rel_path}:{line}: RU table key must be a string literal")
        key = k_node.value
        try:
            value = ast.literal_eval(v_node)
        except Exception as exc:
            raise ScanError(f"{rel_path}:{k_node.lineno}: non-literal RU value for {key!r}") from exc
        if not isinstance(value, str):
            raise ScanError(f"{rel_path}:{k_node.lineno}: RU value for {key!r} must be a string literal")
        if key in catalogue.key_lines:
            catalogue.duplicates.append((key, k_node.lineno, catalogue.key_lines[key]))
        else:
            catalogue.key_lines[key] = k_node.lineno
        catalogue.keys[key] = value


def load_catalogue(root: Path) -> Catalogue:
    path = _catalogue_path(root)
    if not path.is_file():
        raise ScanError(f"catalogue not found: {path}")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    ru_node = None
    for node in ast.walk(tree):
        target_name = None
        value_node = None
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "TRANSLATIONS" for t in node.targets):
                target_name = "TRANSLATIONS"
                value_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "TRANSLATIONS":
            target_name = "TRANSLATIONS"
            value_node = node.value
        if target_name == "TRANSLATIONS" and isinstance(value_node, ast.Dict):
            for k, v in zip(value_node.keys, value_node.values):
                if isinstance(k, ast.Constant) and k.value == "ru" and isinstance(v, ast.Dict):
                    ru_node = v
                    break
            break
    if ru_node is None:
        raise ScanError(f"TRANSLATIONS['ru'] not found in {path}")
    catalogue = Catalogue(path="src/ui/text/i18n.py")
    for k_node, v_node in zip(ru_node.keys, ru_node.values):
        if not (isinstance(k_node, ast.Constant) and isinstance(k_node.value, str)):
            continue
        key = k_node.value
        if key in catalogue.key_lines:
            catalogue.duplicates.append((key, k_node.lineno, catalogue.key_lines[key]))
        else:
            catalogue.key_lines[key] = k_node.lineno
        try:
            value = ast.literal_eval(v_node)
        except Exception:
            continue
        if isinstance(value, str):
            catalogue.keys[key] = value
    for rel_path in _RU_DOMAIN_MODULES:
        _merge_ru_module(root, rel_path, catalogue)
    catalogue.legacy_keys = dict(catalogue.keys)
    pack_keys, pack_findings = load_packs(root)
    catalogue.pack_keys = pack_keys
    catalogue.pack_findings = pack_findings
    for key, value in pack_keys.items():
        if key not in catalogue.keys:
            catalogue.keys[key] = value
    return catalogue


class ScanError(RuntimeError):
    """The scanner could not run meaningfully (missing catalogue, empty corpus, no sinks)."""


# --------------------------------------------------------------------------------------------------------------------
# Allowlist / baseline file
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AllowEntry:
    rule: str
    path: str
    subject: str
    reason: str
    lineno: int = 0


@dataclass
class Allowlist:
    baseline: dict[tuple[str, str], int] = field(default_factory=dict)
    allows: list[AllowEntry] = field(default_factory=list)
    baseline_reason: str = ""


class AllowlistError(ValueError):
    pass


def load_allowlist(path: Path) -> Allowlist:
    allowlist = Allowlist()
    if not path.is_file():
        return allowlist
    section = ""
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            if line.lower().startswith("# baseline-reason:"):
                allowlist.baseline_reason = line.split(":", 1)[1].strip()
            continue
        if line in ("[baseline]", "[allow]"):
            section = line[1:-1]
            continue
        if section == "baseline":
            parts = raw.rstrip("\n").split("\t")
            if len(parts) != 3:
                raise AllowlistError(f"{path}:{lineno}: baseline lines are 'rule<TAB>path<TAB>count'")
            rule, rel_path, count_text = (p.strip() for p in parts)
            if rule not in BASELINE_RULES:
                raise AllowlistError(f"{path}:{lineno}: unknown baseline rule {rule!r}")
            try:
                count = int(count_text)
            except ValueError as exc:
                raise AllowlistError(f"{path}:{lineno}: baseline count is not an integer") from exc
            if count < 0:
                raise AllowlistError(f"{path}:{lineno}: baseline count must be >= 0")
            allowlist.baseline[(rule, rel_path)] = count
        elif section == "allow":
            parts = raw.rstrip("\n").split("\t")
            if len(parts) < 4:
                raise AllowlistError(f"{path}:{lineno}: allow lines are 'rule<TAB>path<TAB>json-subject<TAB>reason'")
            rule, rel_path, subject_json = (p.strip() for p in parts[:3])
            reason = "\t".join(parts[3:]).strip()
            if rule not in ALL_RULES:
                raise AllowlistError(f"{path}:{lineno}: unknown rule {rule!r}")
            if not reason:
                raise AllowlistError(f"{path}:{lineno}: allow entry needs a non-empty reason")
            if rel_path in ("", "*") or rule == "*":
                raise AllowlistError(f"{path}:{lineno}: blanket allow entries are not permitted")
            try:
                subject = json.loads(subject_json)
            except json.JSONDecodeError as exc:
                raise AllowlistError(f"{path}:{lineno}: allow subject is not JSON-encoded") from exc
            if not isinstance(subject, str) or subject in ("", "*"):
                raise AllowlistError(f"{path}:{lineno}: allow subject must be a concrete non-empty string")
            allowlist.allows.append(AllowEntry(rule, rel_path, subject, reason, lineno))
        else:
            raise AllowlistError(f"{path}:{lineno}: entry outside [baseline]/[allow] section")
    return allowlist


def write_allowlist(path: Path, allowlist: Allowlist, reason: str) -> None:
    if not reason.strip():
        raise AllowlistError("--write-baseline needs a non-empty --reason")
    lines = [
        "# RVE i18n gate allowlist and baseline (src/devtools/check_rve_translations.py).",
        "#",
        "# [baseline] accepts the CURRENT raw UI debt as per-(rule, file) counts; the gate fails when a count",
        "# grows or a new file appears. [allow] entries exempt one concrete catalogue/dynamic finding with a",
        "# reason. Blanket entries (path '*', subject '*') are rejected by the loader.",
        "#",
        f"# baseline-reason: {reason.strip()}",
        "",
        "[baseline]",
    ]
    for (rule, rel_path), count in sorted(allowlist.baseline.items()):
        lines.append(f"{rule}\t{rel_path}\t{count}")
    lines.extend(["", "[allow]"])
    for entry in sorted(allowlist.allows, key=lambda e: (e.rule, e.path, e.subject)):
        lines.append(
            f"{entry.rule}\t{entry.path}\t{json.dumps(entry.subject, ensure_ascii=False)}\t{entry.reason}"
        )
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------------------------------------------------
# AST helpers
# --------------------------------------------------------------------------------------------------------------------

_SETTER_ARG0 = {
    "setText", "setToolTip", "setStatusTip", "setWhatsThis", "setPlaceholderText", "setWindowTitle",
    "setTitle", "setLabelText", "setMarkdown", "setHtml", "setPlainText", "setAccessibleDescription",
    "setAccessibleName",
}
_SETTER_ARG1 = {"setTabText", "setItemText"}
_DIALOG_ARG0 = {"NotificationOverlay", "RegularQTPopup", "ConfirmPopup", "TextOutputPopup", "IndependentQTPopup"}
_DIALOG_TITLE_KW = {
    "RegularQTPopup", "ConfirmPopup", "confirm", "warn", "TextOutputPopup", "DownloadProgressPopup",
    "SetupDownloadPopup", "SettingUpBackendPopup", "DisplayCommandOutputPopup",
}
_QFILEDIALOG_METHODS = {"getOpenFileName", "getSaveFileName", "getExistingDirectory", "getOpenFileNames"}
_QFILEDIALOG_FILTER_METHODS = {"getOpenFileName", "getSaveFileName", "getOpenFileNames"}
_QMESSAGEBOX_METHODS = {"information", "warning", "critical", "question", "about", "aboutQt"}
_DEFAULT_TEXT_PARAMS = {"title", "message", "caption", "yes_text", "no_text"}

_TRANSLATION_METHODS = {"translate", "tr", "trf", "tooltip"}
_TRANSLATABLE_FUNCS = {"translatable_text", "translatable_tooltip", "translatable_placeholder", "translatable_callback"}


def _attr_chain(node: ast.AST) -> list[str]:
    parts: list[str] = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
    elif isinstance(current, ast.Call):
        # e.g. super().__init__ -> represent as "super()" + attr already appended
        if isinstance(current.func, ast.Name) and current.func.id == "super":
            parts.append("super()")
        else:
            parts.append("<call>")
    return list(reversed(parts))


def _is_i18n_base(base: str, i18n_names: set[str]) -> bool:
    return base in i18n_names or base == "i18n"


def _is_qca_translate(chain: Sequence[str]) -> bool:
    return bool(chain) and chain[-1] == "translate" and any(
        part in {"QCoreApplication", "QApplication", "QtCore", "QtWidgets"} for part in chain[:-1]
    )


def _translation_wrapper_kind(call: ast.Call, chain: Sequence[str], i18n_names: set[str]) -> str | None:
    if not chain:
        return None
    name = chain[-1]
    if _is_qca_translate(chain):
        return "qca"
    if len(chain) >= 2 and _is_i18n_base(chain[-2], i18n_names):
        if name in _TRANSLATION_METHODS:
            return name
        if name in _TRANSLATABLE_FUNCS:
            return "translatable"
    if len(chain) >= 2 and name in ("tr", "trf") and "i18n" in chain[:-1]:
        # `sli_ui_toolkit.i18n.tr(...)` / `toolkit.i18n.tr(...)` without an alias import.
        return name
    if len(chain) >= 2 and name in _TRANSLATABLE_FUNCS:
        return "translatable"
    if len(chain) == 1 and name in _TRANSLATION_METHODS:
        return name
    if len(chain) == 1 and name in _TRANSLATABLE_FUNCS:
        return "translatable"
    if len(chain) == 2 and chain[0] == "self" and name == "tr":
        return "tr"
    return None


def _is_translation_call(node: ast.AST, i18n_names: set[str]) -> bool:
    if not isinstance(node, ast.Call):
        return False
    return _translation_wrapper_kind(node, _attr_chain(node.func), i18n_names) is not None


def _keyword(call: ast.Call, name: str) -> ast.AST | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _arg_or_kw(call: ast.Call, index: int, kw_name: str | None = None) -> ast.AST | None:
    if index < len(call.args):
        return call.args[index]
    if kw_name is not None:
        return _keyword(call, kw_name)
    return None


@dataclass(frozen=True)
class Template:
    template: str
    literal_text: str
    is_fstring: bool


def _template_of(node: ast.AST) -> Template | None:
    """Fold a constant/f-string/concatenation/format expression into a template, or return None if dynamic."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return Template(node.value, node.value, False)
    if isinstance(node, ast.JoinedStr):
        template_parts: list[str] = []
        literal_parts: list[str] = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                template_parts.append(value.value)
                literal_parts.append(value.value)
            elif isinstance(value, ast.FormattedValue):
                expr = ast.unparse(value.value) if hasattr(ast, "unparse") else "?"
                template_parts.append("{" + expr + "}")
            else:
                return None
        return Template("".join(template_parts), "".join(literal_parts), True)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _template_of(node.left)
        right = _template_of(node.right)
        if left is not None and right is not None:
            return Template(
                left.template + right.template,
                left.literal_text + right.literal_text,
                left.is_fstring or right.is_fstring,
            )
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format":
        receiver = _template_of(node.func.value)
        if receiver is not None:
            return Template(receiver.template, receiver.literal_text, True)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        receiver = _template_of(node.left)
        if receiver is not None:
            return Template(receiver.template, receiver.literal_text, True)
    return None


def _iter_formatted_values(node: ast.AST) -> Iterable[ast.AST]:
    if isinstance(node, ast.JoinedStr):
        for value in node.values:
            if isinstance(value, ast.FormattedValue):
                yield value.value
            else:
                yield from _iter_formatted_values(value)
    elif isinstance(node, ast.BinOp):
        yield from _iter_formatted_values(node.left)
        yield from _iter_formatted_values(node.right)


def _snippet(lines: Sequence[str], line: int, max_len: int = 140) -> str:
    if 1 <= line <= len(lines):
        text = lines[line - 1].strip()
        if len(text) > max_len:
            text = text[: max_len - 1] + "…"
        return text
    return ""


def _stringish(node: ast.AST) -> bool:
    """True for expressions that are syntactically text-like (used only to disambiguate Qt drawText overloads)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return True
    if isinstance(node, ast.JoinedStr):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format":
        return True
    return False


def _draw_text_args(call: ast.Call) -> list[ast.AST]:
    """The text argument(s) of QPainter.drawText/drawStaticText across Qt overloads.

    Overloads: (point, text); (x, y, text); (rect, flags, text); (rect, text, option);
    (rect, flags, text, boundingRect). The trailing bounding rect/flags must never be read as text.
    """
    keyword_text = _keyword(call, "text")
    if keyword_text is not None:
        return [keyword_text]
    args = call.args
    if len(args) < 2:
        return []
    if len(args) == 2:
        return [args[1]]
    if len(args) == 3:
        if _stringish(args[1]) and not _stringish(args[2]):
            return [args[1]]           # (rect, text, option)
        if _stringish(args[2]):
            return [args[2]]           # (rect, flags, text) / (x, y, text)
        # Neither is syntactically a literal: include both candidates (a bound variable may resolve to prose;
        # a flags/option argument resolves to nothing and is ignored downstream).
        return [args[1], args[2]]
    # 4+ args: (rect, flags, text, boundingRect) - text is the third argument, not the trailing rect.
    candidates: list[ast.AST] = [args[2]]
    if _stringish(args[1]):
        candidates.append(args[1])
    return candidates


def _sink_nodes(call: ast.Call, chain: Sequence[str]) -> list[ast.AST]:
    """Visible text arguments for one semantic sink call.

    Every matching category contributes independently (no elif chain), so a call that carries both a message and a
    title/button label - RegularQTPopup(message, title=...), ConfirmPopup(message, yes_text=..., no_text=...) - has
    every visible argument inspected.
    """
    name = chain[-1] if chain else ""
    nodes: list[ast.AST] = []

    def add(node: ast.AST | None) -> None:
        if node is not None:
            nodes.append(node)

    # Widget text setters.
    if name in _SETTER_ARG0:
        add(_arg_or_kw(call, 0, "text"))
    if name in _SETTER_ARG1:
        add(_arg_or_kw(call, 1, "text"))
    # Combo items.
    if name == "addItem":
        add(_arg_or_kw(call, 0, "text"))
    if name == "addItems":
        node = _arg_or_kw(call, 0, "texts")
        if isinstance(node, (ast.List, ast.Tuple)):
            nodes.extend(node.elts)
        else:
            add(node)
    # Painted text.
    if name in ("drawText", "drawStaticText"):
        nodes.extend(_draw_text_args(call))
    # App helper/constructors.
    if name == "_tk_button":
        add(_arg_or_kw(call, 0, "text"))
    if name == "Text":
        add(_arg_or_kw(call, 0, "text"))
    if name == "Button":
        node = _keyword(call, "text")
        if node is None and call.args and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str):
            node = call.args[0]
        add(node)
    if name == "ButtonRow":
        add(_arg_or_kw(call, 0, "text"))
    if name in ("QLabel", "QPushButton", "QCheckBox", "QAction"):
        add(_arg_or_kw(call, 0, "text"))
    if name == "ContextMenuAction":
        add(_arg_or_kw(call, 1, "text"))
        add(_keyword(call, "label"))
    if name == "HeadingBlock":
        add(_arg_or_kw(call, 0, "text"))
    if name == "InlineSpan":
        add(_arg_or_kw(call, 1, "text"))
    if name == "PropertyRow":
        add(_arg_or_kw(call, 0, "label"))
    if name == "PropertySection":
        add(_arg_or_kw(call, 0, "title"))
    if name == "PropertiesTab":
        add(_arg_or_kw(call, 0, "title"))
    if name == "QueueProperties":
        for kw_name in ("name", "subtitle", "probe_caption"):
            add(_keyword(call, kw_name))
    if name == "ActionSpec":
        for kw_name in ("text", "tip"):
            add(_keyword(call, kw_name))
    # App dialogs/toasts/popups: message, title and confirm button labels are independent visible channels.
    if name in _DIALOG_ARG0:
        add(_arg_or_kw(call, 0, "message"))
    if name == "confirm":
        add(_arg_or_kw(call, 1, "message"))
    if name == "warn":
        add(_arg_or_kw(call, 1, "message"))
    if name in _DIALOG_TITLE_KW:
        add(_keyword(call, "title"))
    if name in ("ConfirmPopup", "confirm", "warn"):
        for kw_name in ("yes_text", "no_text"):
            add(_keyword(call, kw_name))
    # QFileDialog captions/filters: keywords and PySide6 positional indices
    # (parent, caption, dir, filter, ...) / getExistingDirectory(parent, caption, dir, options).
    if name in _QFILEDIALOG_METHODS and len(chain) >= 2 and chain[-2] in ("QFileDialog", "QFileDialogStatic"):
        add(_keyword(call, "caption"))
        if len(call.args) > 1:
            add(call.args[1])
        if name in _QFILEDIALOG_FILTER_METHODS:
            add(_keyword(call, "filter"))
            if len(call.args) > 3:
                add(call.args[3])
    if name in _QMESSAGEBOX_METHODS and any(p == "QMessageBox" for p in chain[:-1]):
        for idx in (1, 2):
            add(_arg_or_kw(call, idx))
    if name == "__init__" and len(chain) >= 2 and chain[-2] == "super()":
        add(_keyword(call, "title"))
    return nodes


# --------------------------------------------------------------------------------------------------------------------
# Scanner
# --------------------------------------------------------------------------------------------------------------------

_SCOPE_EXCLUDE_PREFIXES = (
    "src/ui/devtools/",
    "src/ui/capture/",
)


def discover_files(root: Path) -> list[Path]:
    """Production UI/helper files in the scan scope (deterministic sorted order)."""
    files: list[Path] = []
    single = [root / "REAL-Video-Enhancer.py", root / "src" / "Backendhandler.py", root / "src" / "render_jobs.py"]
    files.extend(p for p in single if p.is_file())
    for pattern in (
        "src/ui/**/*.py",
        "src/preview/**/*.py",
        "src/models/*.py",
        "src/integrations/*.py",
        "src/jobs/render_job.py",
    ):
        for path in sorted(root.glob(pattern)):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if rel == "src/ui/text/i18n.py":
                continue
            if any(rel.startswith(prefix) for prefix in _SCOPE_EXCLUDE_PREFIXES):
                continue
            files.append(path)
    # De-duplicate while keeping sorted deterministic order by relative path.
    by_rel = {p.relative_to(root).as_posix(): p for p in files}
    return [by_rel[rel] for rel in sorted(by_rel)]


@dataclass
class ScanResult:
    root: Path
    findings: list[Finding] = field(default_factory=list)
    suppressed: list[Finding] = field(default_factory=list)
    files_scanned: int = 0
    sinks_seen: int = 0
    catalogue: Catalogue | None = None
    local_sink_params: dict[str, dict[int, str]] = field(default_factory=dict)


def _comment_directive(lines: Sequence[str], line: int, directive: str) -> tuple[bool, str]:
    """Return (present, reason) for ``# <directive>[: reason]`` on a 1-based line."""
    if not (1 <= line <= len(lines)):
        return False, ""
    text = lines[line - 1]
    marker = f"# {directive}"
    idx = text.find(marker)
    if idx < 0:
        return False, ""
    rest = text[idx + len(marker):]
    if rest.startswith(":"):
        reason = rest[1:].strip()
    else:
        reason = rest.strip()
    # Strip a trailing explanation after the marker only if it started with a colon; otherwise the rest is the reason.
    return True, reason


def _suppression_for(finding: Finding, lines: Sequence[str]) -> tuple[bool, bool]:
    """Return (suppressed, missing_reason)."""
    candidate_lines = {finding.line}
    if finding.call_line:
        candidate_lines.add(finding.call_line)
    for line in candidate_lines:
        present, reason = _comment_directive(lines, line, "i18n-ok")
        if present:
            if reason:
                return True, False
            return False, True
    for line in candidate_lines:
        if line - 1 >= 1:
            present, reason = _comment_directive(lines, line - 1, "i18n-ignore-next-line")
            if present:
                if reason:
                    return True, False
                return False, True
    return False, False


def _collect_local_sink_params(tree: ast.AST) -> dict[str, dict[int, str]]:
    """One-level helper propagation: local function params forwarded to a known sink.

    E.g. ``queue_properties._video_section``'s nested ``add(label, ...)`` forwards ``label`` to ``PropertyRow``;
    callers ``add("Codec", ...)`` are sink sites too. Maps function name -> {param_index: role}.
    """
    sink_names = (
        _SETTER_ARG0 | _SETTER_ARG1 | _DIALOG_ARG0 | _DIALOG_TITLE_KW | {"Text", "Button", "ButtonRow", "QLabel",
        "QPushButton", "QCheckBox", "QAction", "ContextMenuAction", "HeadingBlock", "InlineSpan", "PropertyRow",
        "PropertySection", "PropertiesTab", "QueueProperties", "ActionSpec", "confirm", "warn", "_tk_button"}
    )
    found: dict[str, dict[int, str]] = {}
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        params = [a.arg for a in func.args.args]
        if not params:
            continue
        mapping: dict[int, str] = {}
        for node in ast.walk(func):
            if not isinstance(node, ast.Call):
                continue
            chain = _attr_chain(node.func)
            if not chain or chain[-1] not in sink_names:
                continue
            for arg in _sink_nodes(node, chain):
                if isinstance(arg, ast.Name) and arg.id in params:
                    mapping[params.index(arg.id)] = f"local:{func.name}"
        if mapping:
            found[func.name] = mapping
    return found


def _classify_finding_subject(template: Template) -> str:
    return template.template


class _FileScanner:
    #: Parser/format plumbing calls whose string arguments are delimiters, regexes or lookup keys, not UI prose.
    _NON_UI_STRING_CALLS = frozenset({
        "split", "rsplit", "partition", "rpartition", "startswith", "endswith", "replace", "strip", "lstrip",
        "rstrip", "lower", "upper", "find", "rfind", "index", "join", "encode", "decode", "format_map",
        "compile", "match", "search", "fullmatch", "sub", "subn", "strftime", "strptime",
        "getattr", "setattr", "hasattr", "delattr",
    })
    _LOG_CALL_NAMES = frozenset({"log", "print", "telemetry", "errorAndLog", "debug", "warning", "info"})
    _PARSER_BINDING_NAMES = frozenset({
        "marker", "pattern", "regex", "sep", "separator", "prefix", "suffix", "token", "key", "keys",
        "field", "fields", "delimiter",
    })

    def __init__(self, root: Path, path: Path, catalogue: Catalogue, i18n_names: set[str],
                 local_sink_params: dict[str, dict[int, str]]):
        self.root = root
        self.path = path
        self.rel = path.relative_to(root).as_posix()
        self.catalogue = catalogue
        self.i18n_names = i18n_names
        self.local_sink_params = local_sink_params
        self.source = path.read_text(encoding="utf-8")
        self.lines = self.source.splitlines()
        self.findings: list[Finding] = []
        self.sinks_seen = 0
        #: Lexical binding scopes: name -> list of value AST nodes assigned to it in that scope.
        self.scopes: list[dict[str, list[ast.AST]]] = [{}]
        self._seen_finding_keys: set[tuple] = set()

    def _add(self, rule: str, node: ast.AST, subject: str, call_line: int = 0, detail: str = "") -> None:
        line = getattr(node, "lineno", 1)
        col = getattr(node, "col_offset", 0)
        dedupe_key = (rule, line, col, subject, detail)
        if dedupe_key in self._seen_finding_keys:
            return
        self._seen_finding_keys.add(dedupe_key)
        self.findings.append(Finding(
            rule=rule, path=self.rel, line=line, col=col, subject=subject,
            snippet=_snippet(self.lines, line), call_line=call_line, detail=detail,
        ))

    def scan(self) -> None:
        tree = ast.parse(self.source, filename=str(self.path))
        # Pre-populate module-level bindings so functions can reference constants declared later in the module.
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    self._record_binding(target, stmt.value)
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                self._record_binding(stmt.target, stmt.value)
        self._walk(tree)
        self._scan_helpers(tree)

    # -- scopes / simple constant assignments ------------------------------------------------------------
    def _record_binding(self, target: ast.AST, value: ast.AST) -> None:
        if isinstance(target, ast.Name):
            bucket = self.scopes[-1].setdefault(target.id, [])
            if not any(id(existing) == id(value) for existing in bucket):
                bucket.append(value)
        elif (isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List))
              and len(target.elts) == len(value.elts)):
            for sub_target, sub_value in zip(target.elts, value.elts):
                self._record_binding(sub_target, sub_value)

    def _lookup_bindings(self, name: str) -> list[ast.AST]:
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return []

    def _walk(self, node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self._visit_function_defaults(node)
            self.scopes.append({})
            for stmt in node.body:
                self._walk(stmt)
            self.scopes.pop()
            return
        if isinstance(node, ast.ClassDef):
            self.scopes.append({})
            for stmt in node.body:
                self._walk(stmt)
            self.scopes.pop()
            return
        if isinstance(node, ast.Assign):
            if node.value is not None:
                self._walk(node.value)
            for target in node.targets:
                self._walk(target)
                self._record_binding(target, node.value)
                self._visit_text_binding(target, node.value, getattr(node, "lineno", 1))
            return
        if isinstance(node, ast.AnnAssign):
            if node.value is not None:
                self._walk(node.value)
            self._walk(node.target)
            if node.value is not None:
                self._record_binding(node.target, node.value)
                self._visit_text_binding(node.target, node.value, getattr(node, "lineno", 1))
            return
        if isinstance(node, ast.Call):
            self._visit_catalogue_call(node)
            self._visit_call(node)
            for child in ast.iter_child_nodes(node):
                self._walk(child)
            return
        for child in ast.iter_child_nodes(node):
            self._walk(child)

    # -- catalogue / translation wrappers ----------------------------------------------------------------
    def _check_key(self, node: ast.AST, call_line: int, *, allow_data: bool = True, rule: str = RULE_MISSING_KEY,
                   _seen: set[int] | None = None) -> None:
        if isinstance(node, ast.Name):
            seen = _seen if _seen is not None else set()
            if id(node) in seen:
                return
            seen.add(id(node))
            for binding in self._lookup_bindings(node.id):
                if id(binding) in seen:
                    continue
                seen.add(id(binding))
                self._check_key(binding, call_line, allow_data=allow_data, rule=rule, _seen=seen)
            return
        template = _template_of(node)
        if template is None:
            return
        template_text = template.template
        if allow_data and not template.is_fstring and not _has_prose(template_text) and not _is_key_candidate(template_text):
            return
        if self.catalogue.has_key(template_text):
            return
        if not template.is_fstring and not _is_key_candidate(template_text) and not _looks_like_pack_key(template_text):
            return
        self._add(rule, node, template_text, call_line)

    def _visit_catalogue_call(self, node: ast.Call) -> None:
        chain = _attr_chain(node.func)
        kind = _translation_wrapper_kind(node, chain, self.i18n_names)
        if kind is None:
            return
        if kind == "qca":
            key_node = _arg_or_kw(node, 1)
            if key_node is not None:
                self._check_key(key_node, node.lineno)
        elif kind == "tooltip":
            # Every positional argument (title and each line) is a catalogue part.
            for arg in node.args:
                self._check_key(arg, node.lineno)
            for kw in node.keywords:
                if kw.arg not in ("parent",):
                    self._check_key(kw.value, node.lineno)
        elif kind in ("translate", "tr", "trf", "translatable"):
            key_node = _arg_or_kw(node, 0, "text")
            if key_node is not None:
                self._check_key(key_node, node.lineno)

    # -- semantic sinks -----------------------------------------------------------------------------------
    def _visit_call(self, node: ast.Call) -> None:
        chain = _attr_chain(node.func)
        if not chain:
            return
        if _translation_wrapper_kind(node, chain, self.i18n_names) is not None:
            return
        name = chain[-1]
        sink_nodes = _sink_nodes(node, chain)
        local_mapping = self.local_sink_params.get(name) if len(chain) == 1 else None
        if local_mapping:
            for index, role in local_mapping.items():
                arg = _arg_or_kw(node, index)
                if arg is not None:
                    sink_nodes.append(arg)
        if not sink_nodes:
            return
        self.sinks_seen += 1
        seen_nodes: set[int] = set()
        for arg in sink_nodes:
            if id(arg) in seen_nodes:
                continue
            seen_nodes.add(id(arg))
            self._analyze_raw_expression(arg, node.lineno, rule=RULE_RAW_SINK)

    def _analyze_raw_expression(self, node: ast.AST, call_line: int, *, rule: str = RULE_RAW_SINK,
                                seen_nodes: set[int] | None = None, detail: str = "") -> None:
        # A translation wrapper call is checked by the catalogue pass; its result is not raw.
        if _is_translation_call(node, self.i18n_names):
            return
        if seen_nodes is None:
            seen_nodes = set()
        if isinstance(node, ast.Name):
            if id(node) in seen_nodes:
                return
            seen_nodes.add(id(node))
            for binding in self._lookup_bindings(node.id):
                if id(binding) in seen_nodes:
                    continue
                seen_nodes.add(id(binding))
                self._analyze_raw_expression(binding, call_line, rule=rule, seen_nodes=seen_nodes, detail=detail)
            return
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
            if _has_prose(text):
                self._add(rule, node, text, call_line, detail)
            return
        if isinstance(node, ast.JoinedStr):
            template = _template_of(node)
            if template is not None:
                # Prose in literal parts, or a literal prose fallback inside a formatted expression.
                if _has_prose(template.literal_text):
                    self._add(rule, node, template.template, call_line, detail)
                else:
                    for formatted in _iter_formatted_values(node):
                        self._analyze_raw_expression(
                            formatted, call_line, rule=rule, seen_nodes=seen_nodes, detail=detail)
            return
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Add):
                combined = _template_of(node)
                if combined is not None:
                    if _has_prose(combined.literal_text):
                        self._add(rule, node, combined.template, call_line, detail)
                    else:
                        for formatted in _iter_formatted_values(node):
                            self._analyze_raw_expression(
                                formatted, call_line, rule=rule, seen_nodes=seen_nodes, detail=detail)
                    return
                self._analyze_raw_expression(node.left, call_line, rule=rule, seen_nodes=seen_nodes, detail=detail)
                self._analyze_raw_expression(node.right, call_line, rule=rule, seen_nodes=seen_nodes, detail=detail)
                return
            if isinstance(node.op, ast.Mod):
                template = _template_of(node)
                if template is not None and _has_prose(template.literal_text):
                    self._add(rule, node, template.template, call_line, detail)
                else:
                    # "%s" % "Hello": the format string has no prose but the substituted argument does.
                    self._analyze_raw_expression(node.right, call_line, rule=rule, seen_nodes=seen_nodes, detail=detail)
                return
            return
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "format":
                template = _template_of(node)
                if template is not None and _has_prose(template.literal_text):
                    self._add(rule, node, template.template, call_line, detail)
                else:
                    # "{}".format("Hello"): inspect the arguments substituted into the user-visible template.
                    for arg in node.args:
                        self._analyze_raw_expression(arg, call_line, rule=rule, seen_nodes=seen_nodes, detail=detail)
                    for kw in node.keywords:
                        self._analyze_raw_expression(
                            kw.value, call_line, rule=rule, seen_nodes=seen_nodes, detail=detail)
            return
        if isinstance(node, ast.BoolOp):
            for value in node.values:
                self._analyze_raw_expression(value, call_line, rule=rule, seen_nodes=seen_nodes, detail=detail)
            return
        if isinstance(node, ast.IfExp):
            self._analyze_raw_expression(node.body, call_line, rule=rule, seen_nodes=seen_nodes, detail=detail)
            self._analyze_raw_expression(node.orelse, call_line, rule=rule, seen_nodes=seen_nodes, detail=detail)
            return
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            for elt in node.elts:
                self._analyze_raw_expression(elt, call_line, rule=rule, seen_nodes=seen_nodes, detail=detail)
            return
        if isinstance(node, ast.Subscript):
            # Constant tuple/list/dict literal subscript: values = ("a", "Hello"); Text(values[1]).
            base_nodes: list[ast.AST] = []
            if isinstance(node.value, ast.Name):
                base_nodes = self._lookup_bindings(node.value.id)
            elif isinstance(node.value, (ast.Tuple, ast.List, ast.Dict)):
                base_nodes = [node.value]
            if isinstance(node.slice, ast.Constant):
                index = node.slice.value
                for base in base_nodes:
                    if isinstance(base, (ast.Tuple, ast.List)) and isinstance(index, int):
                        if -len(base.elts) <= index < len(base.elts):
                            self._analyze_raw_expression(
                                base.elts[index], call_line, rule=rule, seen_nodes=seen_nodes, detail=detail)
                    elif isinstance(base, ast.Dict):
                        for key_node, value_node in zip(base.keys, base.values):
                            if isinstance(key_node, ast.Constant) and key_node.value == index:
                                self._analyze_raw_expression(
                                    value_node, call_line, rule=rule, seen_nodes=seen_nodes, detail=detail)
            return
        # Attribute state written in another method, dynamic calls etc: documented flow-insensitive boundary.

    # -- defaults and bindings ----------------------------------------------------------------------------
    def _visit_function_defaults(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        positional = list(node.args.posonlyargs) + list(node.args.args)
        defaults = list(node.args.defaults)
        if defaults:
            for arg, default in zip(positional[len(positional) - len(defaults):], defaults):
                if arg.arg in _DEFAULT_TEXT_PARAMS:
                    self._analyze_raw_expression(default, node.lineno)
        for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
            if default is not None and arg.arg in _DEFAULT_TEXT_PARAMS:
                self._analyze_raw_expression(default, node.lineno)

    def _visit_text_binding(self, target: ast.AST, value: ast.AST, line: int) -> None:
        if not isinstance(target, ast.Name):
            return
        name = target.id.lower()
        if not re.search(r"(tooltip|question|note|caption|message|filter|placeholder|title)$", name):
            return
        if _is_translation_call(value, self.i18n_names):
            return
        # Only flag prose literals/f-strings, not numeric/technical/data constants.
        template = _template_of(value)
        if template is None:
            return
        if _has_prose(template.literal_text):
            self._add(RULE_RAW_BINDING, value, template.template, line)

    # -- semantic helper/table registry (audit A4 pools) -------------------------------------------------
    def _scan_helpers(self, tree: ast.Module) -> None:
        rel = self.rel
        exact = set(HELPER_FUNCTIONS.get(rel, ()))
        prefixes = HELPER_FUNCTION_PREFIXES.get(rel, ())
        if exact or prefixes:
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.name in exact or any(node.name.startswith(p) for p in prefixes):
                        self._scan_helper_function(node)
        tables = set(HELPER_TEXT_TABLES.get(rel, ()))
        suffixes = MODEL_LABEL_TABLE_SUFFIXES.get(rel, ())
        if tables or suffixes:
            for node in tree.body:
                if not isinstance(node, ast.Assign):
                    continue
                for target in node.targets:
                    if not isinstance(target, ast.Name):
                        continue
                    if target.id in tables:
                        self._scan_helper_table_values(node.value, f"table:{target.id}")
                    elif any(target.id.endswith(sfx) for sfx in suffixes) and isinstance(node.value, ast.Dict):
                        for key_node in node.value.keys:
                            if isinstance(key_node, ast.Constant) and isinstance(key_node.value, str):
                                self._analyze_raw_expression(
                                    key_node, key_node.lineno, rule=RULE_RAW_HELPER,
                                    detail=f"model-catalogue:{target.id}")

    def _scan_helper_table_values(self, value: ast.AST, detail: str) -> None:
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            self._analyze_raw_expression(value, value.lineno, rule=RULE_RAW_HELPER, detail=detail)
        elif isinstance(value, ast.Dict):
            for item in value.values:
                self._scan_helper_table_values(item, detail)
        elif isinstance(value, (ast.Tuple, ast.List, ast.Set)):
            for item in value.elts:
                self._scan_helper_table_values(item, detail)

    def _iter_helper_string_exprs(self, node: ast.AST, docstring_ids: set[int],
                                  in_compare: bool = False) -> Iterable[ast.AST]:
        """Top-level string expressions inside a registered UI helper body (docstrings/logs/keys skipped)."""
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in docstring_ids and not in_compare:
                yield node
            return
        if isinstance(node, ast.JoinedStr):
            if not in_compare:
                yield node
            return
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
            if not in_compare and (_stringish(node.left) or _stringish(node.right)):
                yield node
                return
        if isinstance(node, ast.Call):
            chain = _attr_chain(node.func)
            name = chain[-1] if chain else ""
            if name in self._LOG_CALL_NAMES:
                return
            if isinstance(node.func, ast.Attribute) and node.func.attr == "format" and _stringish(node.func.value):
                if not in_compare:
                    yield node
                return
            if name in self._NON_UI_STRING_CALLS:
                # Still inspect the receiver (e.g. `f"...".split(...)` has no prose receiver, but a bound receiver
                # may be a Name); arguments are delimiters/lookup keys, not UI text.
                if isinstance(node.func, ast.Attribute):
                    yield from self._iter_helper_string_exprs(node.func.value, docstring_ids, in_compare)
                return
        if isinstance(node, ast.Compare):
            for child in ast.iter_child_nodes(node):
                yield from self._iter_helper_string_exprs(child, docstring_ids, True)
            return
        if isinstance(node, ast.Subscript):
            yield from self._iter_helper_string_exprs(node.value, docstring_ids, in_compare)
            return
        if isinstance(node, ast.Dict):
            # Dict keys are identifiers/keys; values may be UI prose.
            for value_node in node.values:
                yield from self._iter_helper_string_exprs(value_node, docstring_ids, in_compare)
            return
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id.lower() in self._PARSER_BINDING_NAMES for t in targets):
                return
            if node.value is not None:
                yield from self._iter_helper_string_exprs(node.value, docstring_ids, in_compare)
            return
        if isinstance(node, (ast.Raise, ast.Assert)):
            return
        for child in ast.iter_child_nodes(node):
            yield from self._iter_helper_string_exprs(child, docstring_ids, in_compare)

    def _scan_helper_function(self, func: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        docstring_ids: set[int] = set()
        if (func.body and isinstance(func.body[0], ast.Expr)
                and isinstance(func.body[0].value, ast.Constant) and isinstance(func.body[0].value.value, str)):
            docstring_ids.add(id(func.body[0].value))
        detail = f"helper:{func.name}"
        for stmt in func.body:
            for expr in self._iter_helper_string_exprs(stmt, docstring_ids):
                self._analyze_raw_expression(expr, expr.lineno, rule=RULE_RAW_HELPER, detail=detail)


def _looks_like_pack_key(text: str) -> bool:
    """True for semantic dotted JSON-pack keys such as ``ui.rve_settings.label_language``."""
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)+", text))


def _is_key_candidate(text: str) -> bool:
    """True for strings that are plausibly catalogue keys (prose, fragments, symbols/units with letters)."""
    if not text or not text.strip():
        return False
    if text in PROPER_NAMES:
        return True
    # Catalogue keys include fragments (" elapsed", "frame "), symbols ("—", "5 %"), and prose.
    if not re.search(r"[A-Za-zА-Яа-яЁё0-9]", text):
        return False
    if re.fullmatch(r"[\d\s.,:%+\-×/()]+", text):
        return False
    if _URL_RE.match(text) or _PATH_RE.match(text) or _FILE_NAME_RE.match(text):
        return False
    if _FLAG_RE.match(text) or _ENV_RE.match(text):
        return False
    if text in TECHNICAL_TOKENS:
        return False
    return True


def _catalogue_findings(catalogue: Catalogue) -> list[Finding]:
    findings: list[Finding] = []
    path = catalogue.path
    for key, line, first_line in catalogue.duplicates:
        findings.append(Finding(
            RULE_DUPLICATE_KEY, path, line, 0, key,
            f'duplicate source key "{key}" (first defined at line {first_line})',
            detail=f"first at line {first_line}",
        ))
    findings.extend(catalogue.pack_findings)
    for key, value in catalogue.legacy_keys.items():
        line = catalogue.key_lines.get(key, 1)
        if not value.strip():
            findings.append(Finding(RULE_EMPTY_TRANSLATION, path, line, 0, key, f'empty translation for "{key}"'))
        else:
            if _MARKUP_RE.search(value):
                findings.append(Finding(
                    RULE_MARKUP, path, line, 0, key, f'markup in translated value for "{key}": {value[:80]!r}'))
            key_ph = placeholders(key)
            value_ph = placeholders(value)
            if key_ph != value_ph:
                findings.append(Finding(
                    RULE_PLACEHOLDER_MISMATCH, path, line, 0, key,
                    f'placeholder mismatch for "{key}": key={sorted(key_ph)} ru={sorted(value_ph)}'))
    return findings


# --------------------------------------------------------------------------------------------------------------------
# Dynamic translation domains (known finite key families passed through variables)
# --------------------------------------------------------------------------------------------------------------------

_DOMAIN_KEY_FILES = {
    "src/preview/transport/channel.py": {"PHASE_NAMES": "run-state"},
}
_SPEED_RUNG_FILES = ("src/models/VideoEncoderCatalog.py",)


def _string_values_in_node(node: ast.AST) -> list[str]:
    values: list[str] = []
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        values.append(node.value)
    elif isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        for elt in node.elts:
            values.extend(_string_values_in_node(elt))
    return values


def _domain_findings(root: Path, catalogue: Catalogue) -> list[Finding]:
    findings: list[Finding] = []
    seen: set[tuple[str, str, str]] = set()

    def _emit(rule: str, rel: str, line: int, subject: str, snippet: str, detail: str = "") -> None:
        key = (rule, rel, subject)
        if key in seen:
            return
        seen.add(key)
        findings.append(Finding(rule, rel, line, 0, subject, snippet, detail=detail))

    # 1. Dict/tuple constant domains explicitly known to feed a translation wrapper via a variable.
    for rel, table_map in _DOMAIN_KEY_FILES.items():
        path = root / rel
        if not path.is_file():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in table_map:
                        for value_node in (node.value.values if isinstance(node.value, ast.Dict) else []):
                            if isinstance(value_node, ast.Constant) and isinstance(value_node.value, str):
                                key = value_node.value
                                if key not in catalogue.keys and _has_prose(key):
                                    _emit(
                                        RULE_DOMAIN_KEY, rel, value_node.lineno, key,
                                        f'{table_map[target.id]} key "{key}" is missing from ru catalogue',
                                        table_map[target.id],
                                    )
    # 2. Encoder speed rungs and tune labels (both translated via QCoreApplication.translate(label) in
    #    encoder_options.populate_video_encoder_speed / populate_video_tune): every word label is a catalogue key.
    for rel in _SPEED_RUNG_FILES:
        path = root / rel
        if not path.is_file():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        speed_tables: dict[str, list[tuple[str, int]]] = defaultdict(list)
        tune_labels: list[tuple[str, int]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id.endswith("_RUNGS"):
                        for value in _string_values_in_node(node.value):
                            speed_tables[target.id].append((value, node.lineno))
            elif isinstance(node, ast.Call):
                chain = _attr_chain(node.func)
                if chain and chain[-1] == "Encoder":
                    tunes = _keyword(node, "tunes")
                    if tunes is not None:
                        for value in _string_values_in_node(tunes):
                            tune_labels.append((value, tunes.lineno))
        for table_name, entries in speed_tables.items():
            for value, line in entries:
                # Numeric/NVENC tokens (p1..p7, 13..0, 8..0, 1..7) are technical data; only word labels are keys.
                if not re.fullmatch(r"[A-Za-z_]+", value):
                    continue
                if value not in catalogue.keys:
                    _emit(
                        RULE_DOMAIN_KEY, rel, line, value,
                        f'encoder speed rung "{value}" is missing from ru catalogue',
                        f"{table_name}",
                    )
        for value, line in [("default", 1)] + tune_labels:
            if value not in catalogue.keys:
                _emit(
                    RULE_DOMAIN_KEY, rel, line, value,
                    f'encoder tune label "{value}" is missing from ru catalogue',
                    "encoder-tune",
                )
    return findings


# --------------------------------------------------------------------------------------------------------------------
# Report / check
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class ScanReport:
    root: Path
    findings: list[Finding]
    suppressed: list[Finding]
    files_scanned: int
    sinks_seen: int
    catalogue: Catalogue
    allowlist: Allowlist
    baseline_counts: dict[tuple[str, str], int] = field(default_factory=dict)
    allowed_findings: list[tuple[Finding, AllowEntry]] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    stale_allow: list[AllowEntry] = field(default_factory=list)

    def counts_by_rule(self) -> dict[str, int]:
        return dict(sorted(Counter(f.rule for f in self.findings).items()))

    def counts_by_file(self) -> dict[str, int]:
        return dict(sorted(Counter(f.path for f in self.findings).items()))

    def ok(self) -> bool:
        return not self.violations

    def to_dict(self) -> dict:
        return {
            "ok": self.ok(),
            "files_scanned": self.files_scanned,
            "sinks_seen": self.sinks_seen,
            "counts_by_rule": self.counts_by_rule(),
            "counts_by_file": self.counts_by_file(),
            "suppressed_count": len(self.suppressed),
            "suppressed": [
                {"path": f.path, "line": f.line, "rule": f.rule, "subject": f.subject} for f in self.suppressed
            ],
            "baseline": [
                {"rule": rule, "path": path, "baseline": count,
                 "actual": self.baseline_counts.get((rule, path), 0)}
                for (rule, path), count in sorted(self.allowlist.baseline.items())
            ],
            "baseline_mismatch": [
                {"rule": rule, "path": path, "baseline": self.allowlist.baseline.get((rule, path), 0),
                 "actual": self.baseline_counts.get((rule, path), 0)}
                for rule, path in sorted(set(self.allowlist.baseline) | set(self.baseline_counts))
                if self.allowlist.baseline.get((rule, path), 0) != self.baseline_counts.get((rule, path), 0)
            ],
            "allowed": [
                {"rule": f.rule, "path": f.path, "line": f.line, "subject": f.subject, "reason": e.reason}
                for f, e in self.allowed_findings
            ],
            "stale_allow": [
                {"rule": e.rule, "path": e.path, "subject": e.subject, "reason": e.reason}
                for e in self.stale_allow
            ],
            "findings": [
                {"rule": f.rule, "path": f.path, "line": f.line, "col": f.col,
                 "subject": f.subject, "snippet": f.snippet}
                for f in self.findings
            ],
            "violations": self.violations,
        }


def _scan_files(root: Path, catalogue: Catalogue) -> tuple[list[Finding], list[Finding], int, int]:
    files = discover_files(root)
    if not files:
        raise ScanError(f"no production UI files found under {root}")
    local_sink_params: dict[str, dict[int, str]] = {}
    parsed: list[tuple[Path, ast.AST, str]] = []
    for path in files:
        source = path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError as exc:
            raise ScanError(f"cannot parse {path}: {exc}") from exc
        parsed.append((path, tree, source))
        # Collect helper params per module (map is keyed by function name; collisions are harmless/rare).
        local_sink_params.update(_collect_local_sink_params(tree))
    all_findings: list[Finding] = []
    all_suppressed: list[Finding] = []
    sinks_seen = 0
    for path, tree, source in parsed:
        lines = source.splitlines()
        i18n_names = _i18n_import_names(tree)
        scanner = _FileScanner(root, path, catalogue, i18n_names, local_sink_params)
        scanner.scan()
        sinks_seen += scanner.sinks_seen
        for finding in scanner.findings:
            suppressed, missing_reason = _suppression_for(finding, lines)
            if missing_reason:
                all_findings.append(Finding(
                    RULE_SUPPRESSION_NO_REASON, finding.path, finding.line, finding.col, finding.subject,
                    finding.snippet, finding.call_line,
                    detail="suppression comment needs a non-empty reason",
                ))
            elif suppressed:
                all_suppressed.append(finding)
            else:
                all_findings.append(finding)
    if sinks_seen == 0:
        raise ScanError("scanner saw no semantic sinks - refusing to report a silent pass")
    all_findings.extend(_catalogue_findings(catalogue))
    all_findings.extend(_domain_findings(root, catalogue))
    return all_findings, all_suppressed, len(files), sinks_seen


def _i18n_import_names(tree: ast.AST) -> set[str]:
    names = {"i18n"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "i18n":
                    names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.endswith("i18n"):
                    names.add(alias.asname or alias.name.split(".")[-1])
    return names


def scan_repository(root: Path, allowlist_path: Path | None = None) -> ScanReport:
    root = root.resolve()
    catalogue = load_catalogue(root)
    allow_path = allowlist_path if allowlist_path is not None else root / "src" / "devtools" / "i18n_allowlist.txt"
    allowlist = load_allowlist(allow_path)
    findings, suppressed, files_scanned, sinks_seen = _scan_files(root, catalogue)
    report = ScanReport(root, findings, suppressed, files_scanned, sinks_seen, catalogue, allowlist)
    _evaluate(report)
    return report


def _evaluate(report: ScanReport) -> None:
    allow_map: dict[tuple[str, str, str], AllowEntry] = {}
    for entry in report.allowlist.allows:
        allow_map[(entry.rule, entry.path, entry.subject)] = entry
    used: set[tuple[str, str, str]] = set()
    baseline_actual: Counter[tuple[str, str]] = Counter()
    for finding in report.findings:
        key = (finding.rule, finding.path, finding.subject)
        if key in allow_map:
            entry = allow_map[key]
            report.allowed_findings.append((finding, entry))
            used.add(key)
            continue
        if finding.rule in BASELINE_RULES:
            baseline_actual[(finding.rule, finding.path)] += 1
            continue
        report.violations.append(
            f"{finding.path}:{finding.line}: [{finding.rule}] {finding.subject!r} "
            f"(not in allowlist; snippet: {finding.snippet})"
        )
    report.baseline_counts = dict(baseline_actual)
    # Per-(rule,file) baseline ratchet.
    for (rule, rel_path), actual in sorted(baseline_actual.items()):
        allowed_count = report.allowlist.baseline.get((rule, rel_path), 0)
        if actual > allowed_count:
            report.violations.append(
                f"baseline exceeded for {rule} in {rel_path}: {actual} > {allowed_count}"
            )
    total_actual = sum(baseline_actual.values())
    total_baseline = sum(report.allowlist.baseline.values())
    if total_actual > total_baseline:
        report.violations.append(f"baseline total exceeded: {total_actual} > {total_baseline}")
    for entry in report.allowlist.allows:
        key = (entry.rule, entry.path, entry.subject)
        if key not in used:
            report.stale_allow.append(entry)


def _print_report(report: ScanReport, stream=sys.stdout) -> None:
    print(
        f"scanned {report.files_scanned} files, {report.sinks_seen} sink calls; "
        f"{len(report.findings)} findings, {len(report.suppressed)} suppressed",
        file=stream,
    )
    print("by rule:", json.dumps(report.counts_by_rule(), ensure_ascii=False, sort_keys=True), file=stream)
    print("by file:", json.dumps(report.counts_by_file(), ensure_ascii=False, sort_keys=True), file=stream)
    if report.allowlist.baseline:
        print("baseline (rule, file): baseline -> actual", file=stream)
        for (rule, path), count in sorted(report.allowlist.baseline.items()):
            actual = report.baseline_counts.get((rule, path), 0)
            print(f"  {rule}\t{path}\t{count} -> {actual}", file=stream)
    if report.stale_allow:
        print(f"stale allow entries ({len(report.stale_allow)}):", file=stream)
        for entry in report.stale_allow:
            print(f"  {entry.rule}\t{entry.path}\t{entry.subject!r}", file=stream)
    print("findings:", file=stream)
    for finding in sorted(report.findings, key=lambda f: (f.path, f.line, f.col, f.rule)):
        print(
            f"{finding.path}:{finding.line}:{finding.col}: [{finding.rule}] {finding.snippet}",
            file=stream,
        )
    if report.violations:
        print(f"violations ({len(report.violations)}):", file=stream)
        for violation in report.violations:
            print(f"  {violation}", file=stream)


def _write_baseline_from_report(report: ScanReport, allowlist_path: Path, reason: str) -> None:
    new_baseline = dict(report.allowlist.baseline)
    # Update every baseline rule/file from the current scan.
    for (rule, path), count in report.baseline_counts.items():
        new_baseline[(rule, path)] = count
    for key in list(new_baseline):
        if key not in report.baseline_counts:
            del new_baseline[key]
    new_allowlist = Allowlist(baseline=new_baseline, allows=list(report.allowlist.allows),
                              baseline_reason=reason.strip())
    write_allowlist(allowlist_path, new_allowlist, reason)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RVE i18n AST sink scanner, catalogue check and baseline ratchet.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="fail on new raw sites, missing keys or baseline growth")
    mode.add_argument("--report", action="store_true", help="print current findings with file:line/category/snippet")
    mode.add_argument("--write-baseline", action="store_true", help="update [baseline] counts intentionally")
    parser.add_argument("--json", action="store_true", help="emit the report as JSON")
    parser.add_argument("--root", type=Path, default=None, help="repository root (default: two levels above this script)")
    parser.add_argument("--allowlist", type=Path, default=None, help="allowlist/baseline path")
    parser.add_argument("--reason", default="", help="documented reason for --write-baseline")
    args = parser.parse_args(argv)

    root = args.root if args.root is not None else Path(__file__).resolve().parents[2]
    allowlist_path = args.allowlist if args.allowlist is not None else root / "src" / "devtools" / "i18n_allowlist.txt"
    if args.write_baseline and not args.reason.strip():
        print("error: --write-baseline requires a non-empty --reason", file=sys.stderr)
        return 2
    try:
        report = scan_repository(root, allowlist_path)
    except ScanError as exc:
        print(f"scan error: {exc}", file=sys.stderr)
        return 3
    except AllowlistError as exc:
        print(f"allowlist error: {exc}", file=sys.stderr)
        return 2

    if args.write_baseline:
        try:
            _write_baseline_from_report(report, allowlist_path, args.reason)
        except AllowlistError as exc:
            print(f"allowlist error: {exc}", file=sys.stderr)
            return 2
        print(f"baseline written: {allowlist_path} ({len(report.baseline_counts)} entries; reason: {args.reason.strip()})")
        return 0

    if args.json:
        payload = report.to_dict()
        payload["check_ok"] = report.ok()
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif args.report:
        _print_report(report)

    if args.check or not (args.report or args.json):
        if not args.json:
            _print_report(report) if args.report else None
            if not report.ok():
                print(f"i18n gate FAILED with {len(report.violations)} violation(s)", file=sys.stderr)
            else:
                print(
                    f"i18n gate OK: {report.files_scanned} files, {report.sinks_seen} sinks, "
                    f"{len(report.findings)} findings, {len(report.suppressed)} suppressed, "
                    f"{len(report.allowed_findings)} allowlisted"
                )
        return 0 if report.ok() else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
