"""Package-anchored paths: the evidence corpus lives in the roots declared by ``corpus.yaml``.

While the corpus sat at the repository root every default was cwd-relative, so the CLI only ran from
the checkout root. Anchoring on this file makes ``python -m harness.cli`` independent of where it is
started. A locator that still begins with ``docs/`` is read as ``harness/docs/`` - records taken before
the move keep the provenance string they were written with, and it still resolves.

The model lane moved to ``harness/model/esrgan-compact/``, so ``corpus_roots()`` is the one reader of
``harness/corpus.yaml`` and every index/report goes through it instead of spelling ``docs/wsp``. A
locator whose literal path no longer exists is looked up by basename inside every declared root, so a
citation written before the move (a page, a record file, a legacy claim file) still resolves.

The plans, research, measurements, sessions and notes left this repository for the framework's
knowledge plane (``SLI-framework/projects/rve/docs/``), so a locator that begins with ``projects/``
is resolved against that checkout when it is present and left untouched when it is not.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

HARNESS = Path(__file__).resolve().parent
DOCS = HARNESS / "docs"
ROOT = HARNESS.parent
CORPUS = HARNESS / "corpus.yaml"

#: The framework checkout that holds the knowledge plane; ``RVE_FRAMEWORK_ROOT`` overrides the
#: sibling layout this machine uses (``~/Загрузки/projects/SLI-framework``).
FRAMEWORK = Path(os.environ.get("RVE_FRAMEWORK_ROOT") or ROOT.parent / "SLI-framework")

ROOT_KEYS = ("docs", "pages", "records", "logs")


def corpus_roots() -> list[dict]:
    """The corpus roots declared in ``harness/corpus.yaml``, absolute, in file order.

    Parsed by hand on purpose: this module is imported by the app interpreter too, which carries
    PyYAML for none of its runs. The file is a flat list of `- name:` blocks with four path keys,
    so a tiny reader is enough and it cannot silently reformat the page.
    """
    roots: list[dict] = []
    current: dict | None = None
    for raw in CORPUS.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"-\s*name:\s*(\S+)\s*$", line)
        if m:
            current = {"name": m.group(1)}
            roots.append(current)
            continue
        m = re.match(r"(docs|pages|records|logs):\s*(\S+)\s*$", line)
        if m and current is not None:
            current[m.group(1)] = str(ROOT / m.group(2))
    return roots


def record_globs() -> tuple[str, ...]:
    """One ``*.jsonl`` glob per root's records directory."""
    return tuple(str(Path(root["records"]) / "*.jsonl") for root in corpus_roots())


def claim_globs() -> tuple[str, ...]:
    """One ``claims-*.txt`` glob per root's docs directory."""
    return tuple(str(Path(root["docs"]) / "claims-*.txt") for root in corpus_roots())


def page_dirs() -> tuple[str, ...]:
    return tuple(str(root["pages"]) for root in corpus_roots())


def record_dirs() -> tuple[str, ...]:
    return tuple(str(root["records"]) for root in corpus_roots())


def log_dirs() -> tuple[str, ...]:
    return tuple(str(root["logs"]) for root in corpus_roots())


class AmbiguousLocator(LookupError):
    """A bare filename matches more than one file across the declared corpus roots.

    Refused rather than guessed: the corpus already carries dozens of repeated basenames
    (``baseline.json``, ``*.frames.md5``, per-run ``log.txt``), so "the first match wins" would bind a
    citation to a neighbour's file - a resolved-looking path that is the wrong measurement, which is
    worse than one that fails loudly.
    """

    def __init__(self, name: str, candidates: list[str]) -> None:
        self.name = name
        self.candidates = tuple(sorted(candidates))
        super().__init__(f"{name!r} matches {len(self.candidates)} files in the corpus: "
                         + ", ".join(self.candidates[:4]))


def _by_basename(name: str) -> str | None:
    """Look a bare filename up inside every declared root directory, records first.

    A direct child wins (a page, a record file, a claim file); only then is the root walked, because a
    moved log lives one level down (``logs/hop-roof/<run>.json``). It resolves only when exactly ONE
    file carries the name; two or more raise :class:`AmbiguousLocator` with the candidates listed.
    """
    order = ROOT_KEYS
    direct = sorted({str(Path(root[key]) / name) for key in order for root in corpus_roots()
                     if (Path(root[key]) / name).exists()})
    if len(direct) == 1:
        return direct[0]
    if len(direct) > 1:
        raise AmbiguousLocator(name, direct)
    deep = sorted({str(cand) for key in order for root in corpus_roots()
                   if Path(root[key]).is_dir()
                   for cand in Path(root[key]).rglob(name) if cand.is_file()})
    if len(deep) == 1:
        return deep[0]
    if deep:
        raise AmbiguousLocator(name, deep)
    return None


def doc(rel: str) -> str:
    """Absolute path of a file inside ``harness/docs/``."""
    return str(DOCS / rel)


def resolve(path: str) -> str:
    """Resolve a locator from a record, a verdict or the command line.

    Absolute paths pass through; ``docs/...`` means ``harness/docs/...``; ``projects/...`` means a
    document in the framework's knowledge plane (resolved against the checkout when it exists);
    anything else is tried against the repository root first and left as-is when it does not exist
    there. When the literal path is gone, the basename is looked up inside the declared corpus
    roots, so a citation written before a page moved into ``harness/model/esrgan-compact/`` resolves
    to the file that now holds it.
    """
    if not path:
        return path
    p = Path(path)
    if p.is_absolute():
        return str(p)
    if path.startswith("docs/"):
        cand = DOCS / path[len("docs/"):]
    elif path.startswith("projects/"):
        plane = FRAMEWORK / path
        if plane.exists():
            return str(plane)
        return _by_basename(p.name) or path
    else:
        cand = ROOT / path
    if cand.exists():
        return str(cand)
    return _by_basename(p.name) or (str(cand) if path.startswith("docs/") else path)
