"""The previewer's field ownership: one declared writer per fact, checked by AST.

The audit (`preview-log-audit-2026-12-12`) counted five writers of `_result_generation` and 15 same-name field
groups. W2 brought the page's epoch down to one writer; this file keeps it there and covers the rest of the fields
the state machine actually decides on. The table below is a DECLARATION, not a comment: each row pins where a value
lives, who may write it on a decision, which receiver the attribute hangs on, and why.

The checker is receiver-aware on purpose. A name grep over `src/` finds `_result_generation` in four different
roles:

* `tab._result_generation` in `use_cases/job.py` - the page's FACT, written by its one mint;
* `self._result_generation` in `render_job.py:127` - the canonical STORAGE, written at construction;
* `self._result_generation` in `widgets/video_preview.py:247,440` - the widget's own painted-generation CACHE;
* `_result_generation = _job_field(...)` in `ProcessTab.py:1703` - a descriptor that only delegates.

Only the first is a decision-time writer of the fact. The others are distinct receivers, each named in the
allowlist with a site and a reason, and the widget's two are there only until a follow-up (W5) renames the field
to `_painted_generation`. A second writer on the fact's own receiver, or an undocumented same-name write on any
other receiver, is a finding. `setattr(host, "<fact>", ...)` and the repo's `_set_host("<fact>", ...)` wrapper
are counted as stores, not ignored as reads. So are the two bridge wrappers `_set("<fact>", ...)` and
`_host_set("<fact>", ...)`: both spell the fact as a string, both write the host in the shipped (host-backed) mode,
and neither was visible before the one-owner wave. A census that missed them would report a false green on the
follower's restamp and the file bridge's origin stamp.
"""

from __future__ import annotations

import ast
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ALLOW_PATH = Path(__file__).with_name("preview_ownership_allow.txt")

#: The homes a fact can live in or be written from. `render_job` left `src/preview`; the page is the host whose
#: descriptors delegate to the controllers. Scanning the two together is what makes the collisions discoverable.
PREVIEW = ROOT / "src" / "preview"
JOB = ROOT / "src" / "jobs" / "render_job.py"
PAGE = ROOT / "src" / "ui" / "tabs" / "ProcessTab.py"

#: The parameter names the package uses for the page/host. `holder` is seek's "page or a harness stand-in".
PAGE_RECEIVERS = frozenset({"page", "tab", "host", "holder"})

#: The four setter spellings that are attribute stores even though their fact name is a string argument:
#: Python's `setattr`, the job controller's `_set_host` (exactly `setattr(self._host, name, value)`), and the two
#: bridge wrappers `_set` / `_host_set` (both write the host in the shipped, host-backed mode). Their shared host-page
#: branch below resolves all four to the "page" receiver, which is where these facts live.
SETTER_NAMES = frozenset({"setattr", "_set_host", "_set", "_host_set"})

#: Class-body factories that DEFINE an attribute rather than write its value (the page's delegating descriptors).
DESCRIPTOR_FACTORIES = frozenset({"_job_field", "_compare_field", "_bridge_field", "property"})


# -- the declared table ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FactOwner:
    fact: str
    canonical: str          # where the value LIVES (module path, repo-relative)
    writers: tuple[str, ...]  # modules that may write it on a DECISION
    receiver: str           # the receiver kind the attribute hangs on ("page", "class:C", "descriptor:C", "C")
    why: str


FACTS: tuple[FactOwner, ...] = (
    FactOwner(
        fact="_result_generation",
        canonical="src/jobs/render_job.py",
        writers=("src.preview.use_cases.job",),
        receiver="page",
        why="the page's descriptor delegates to the job controller; the mint is the one decision-time writer",
    ),
    # -- the six fields the field-ownership recon named, consolidated ------------------------------------
    FactOwner(
        fact="_preview_playhead",
        canonical="src/preview/port.py",
        writers=("src.preview.port",),
        receiver="page",
        why="SHOWN: the pane's accepted moment. One setter (port.set_shown_moment) writes it; the follower's "
            "offered-pts restamp and the ASKED/POSITION writes moved to their own fields",
    ),
    FactOwner(
        fact="_preview_asked_moment",
        canonical="src/preview/use_cases/seek.py",
        writers=("src.preview.use_cases.seek",),
        receiver="page",
        why="ASKED: the moment a held press asked for before any answer exists; the ask's one writer stamps it",
    ),
    FactOwner(
        fact="_preview_open_position",
        canonical="src/preview/use_cases/job.py",
        writers=("src.preview.use_cases.job",),
        receiver="page",
        why="POSITION intent for a newly opened file; the hand-over sets it and FileBridge.start opens there",
    ),
    FactOwner(
        fact="_preview_playback_token",
        canonical="src/preview/use_cases/job.py",
        writers=("src.preview.use_cases.job",),
        receiver="page",
        why="one-shot RESULT declaration a job leaves before its finished file opens; the port consumes it once",
    ),
    FactOwner(
        fact="_preview_file_origin",
        canonical="src/preview/file_bridge.py",
        writers=("src.preview.file_bridge",),
        receiver="page",
        why="stable stamp of the decoder's file (RESULT/INPUT), decided once at open and read on every frame",
    ),
    FactOwner(
        fact="_seek_pressed_at",
        canonical="src/preview/use_cases/seek.py",
        writers=("src.preview.use_cases.seek",),
        receiver="page",
        why="the press clock is the session's; one reason-bearing closer in seek clears the page's delegate",
    ),
    FactOwner(
        fact="_opened_at",
        canonical="src/preview/session.py",
        writers=("src.preview.session",),
        receiver="class:PreviewSession",
        why="the one clock a press started; stamped in PreviewSession._begin and read by every turnaround",
    ),
    FactOwner(
        fact="_seek_generation",
        canonical="src/preview/use_cases/seek.py",
        writers=("src.preview.use_cases.seek",),
        receiver="page",
        why="the generation the open ask went out with; set_display_ask is the one decider and the one closer",
    ),
    FactOwner(
        fact="_preview_paused",
        canonical="src/preview/host.py",
        writers=("src.preview.host",),
        receiver="class:PreviewHost",
        why="single owner: PreviewHost.set_held; the job-start writes are lifecycle resets through the delegator",
    ),
    FactOwner(
        fact="_source_warm_tried",
        canonical="src/preview/use_cases/supply.py",
        writers=("src.preview.use_cases.supply",),
        receiver="page",
        why="single decision in warm_source_decoder; the render job's write is one lifecycle reset per new input",
    ),
    FactOwner(
        fact="_source_crop",
        canonical="src/ui/tabs/ProcessTab.py",
        writers=("src.jobs.render_job",),
        receiver="page",
        why="the BORDERS box the running job reported, written through the page field the compare reads",
    ),
    FactOwner(
        fact="_source_crop_path",
        canonical="src/ui/tabs/ProcessTab.py",
        writers=("src.jobs.render_job",),
        receiver="page",
        why="the output path the crop box was parsed from; a box is only valid for that file",
    ),
    FactOwner(
        fact="_queue_pane_decoder",
        canonical="src/preview/queue_pane.py",
        writers=("src.preview.queue_pane",),
        receiver="class:QueuePaneController",
        why="the one decoder serving the queue tab; the controller constructs and replaces it, the page only delegates",
    ),
    FactOwner(
        fact="_queue_pane_path",
        canonical="src/preview/queue_pane.py",
        writers=("src.preview.queue_pane",),
        receiver="class:QueuePaneController",
        why="the file the queue decoder opened; the pane declares the frame's origin from this path",
    ),
    FactOwner(
        fact="_queue_pane_origin",
        canonical="src/preview/queue_pane.py",
        writers=("src.preview.queue_pane",),
        receiver="class:QueuePaneController",
        why="declared where the file is opened and stamped on every frame, so the gate never defaults it to RESULT",
    ),
    FactOwner(
        fact="_parked_moment",
        canonical="src/ui/tabs/ProcessTab.py",
        writers=("src.ui.tabs.ProcessTab",),
        receiver="class:ProcessTab",
        why="a press parked before production; the page's one park method writes it and the tick reads it",
    ),
    FactOwner(
        fact="_render_state",
        canonical="src/ui/tabs/ProcessTab.py",
        writers=("src.ui.tabs.ProcessTab",),
        receiver="class:ProcessTab",
        why="the render control's state; the press handler dispatches on it, not on the toggle's glyph",
    ),
    FactOwner(
        fact="not_ready",
        canonical="src/preview/state.py",
        writers=("src.preview.controller",),
        receiver="PreviewState",
        why="the plate verdict's one field; the controller's state push writes it, dispatch only reads it",
    ),
    FactOwner(
        fact="phase",
        canonical="src/preview/state.py",
        writers=("src.preview.controller",),
        receiver="PreviewState",
        why="the engine's phase, stored by observe; dispatch reads the stored answer and never derives one",
    ),
)


# -- the census -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Write:
    fact: str
    module: str
    line: int
    receiver: str
    spelling: str
    function: str
    construction: bool
    descriptor: bool

    @property
    def site(self) -> str:
        return f"{self.module}:{self.line}"


def _dotted(path: Path) -> str:
    return ".".join(path.relative_to(ROOT).with_suffix("").parts)


def _scan_files() -> list[Path]:
    files = sorted(path for path in PREVIEW.rglob("*.py"))
    files += [JOB, PAGE]
    return [path for path in files if path.is_file()]


def _live_sources() -> dict[str, str]:
    return {_dotted(path): path.read_text(encoding="utf-8") for path in _scan_files()}


def _receiver(expr: ast.AST, cls: str | None, class_body: bool = False) -> str:
    """Resolve an assignment target's owner to a receiver KIND, never to the bare field name."""
    if isinstance(expr, ast.Name):
        if class_body:
            return f"descriptor:{cls}"
        if expr.id == "self":
            return f"class:{cls}" if cls else "self"
        if expr.id in PAGE_RECEIVERS:
            return "page"
        return f"name:{expr.id}"
    if isinstance(expr, ast.Attribute):
        if expr.attr == "_host" and isinstance(expr.value, ast.Name) and expr.value.id == "self":
            return "page"
        if expr.attr == "_state":
            return "PreviewState"
        return f"attr:{ast.unparse(expr)}"
    return f"expr:{ast.unparse(expr)}"


def _state_keyword_write(call: ast.Call) -> bool:
    """`self._state.with_(field=...)` / `replace(state, field=...)` store a field on PreviewState."""
    func = call.func
    if isinstance(func, ast.Attribute) and func.attr == "with_":
        return True
    return isinstance(func, ast.Name) and func.id == "replace" and bool(call.args)


def census(sources: dict[str, str]) -> dict[str, list[Write]]:
    """`{field name: every write of it}`, with the receiver resolved from the AST of each source.

    A pure function over sources so the red probe can feed it a copied, edited module without touching the tree.
    """
    found: dict[str, list[Write]] = {}

    def emit(write: Write) -> None:
        found.setdefault(write.fact, []).append(write)

    for module, source in sources.items():
        tree = ast.parse(source, filename=module)
        parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}

        def enclosing(node: ast.AST) -> str:
            parts: list[str] = []
            current = node
            while current in parents:
                current = parents[current]
                if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    parts.append(current.name)
            return ".".join(reversed(parts)) or "<module>"

        def class_of(node: ast.AST) -> str | None:
            current = node
            while current in parents:
                current = parents[current]
                if isinstance(current, ast.ClassDef):
                    return current.name
            return None

        def class_body(node: ast.AST) -> bool:
            return node in parents and isinstance(parents[node], ast.ClassDef)

        for node in ast.walk(tree):
            # A class-body factory call (_job_field(...)) DEFINES a delegating attribute; it is a spelling of the
            # fact's site, not a decision-time store.
            if class_body(node) and isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                value = node.value
                if (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                        and value.func.id in DESCRIPTOR_FACTORIES):
                    for target in targets:
                        if isinstance(target, ast.Name):
                            emit(Write(target.id, module, node.lineno, f"descriptor:{class_of(node)}",
                                       f"{target.id} = {value.func.id}(...)", enclosing(node), False, True))

            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                targets = [node.target]
            else:
                targets = []
            for target in targets:
                if not isinstance(target, ast.Attribute):
                    continue
                emit(Write(target.attr, module, node.lineno,
                           _receiver(target.value, class_of(node), class_body(node)),
                           f"{ast.unparse(target)} =", enclosing(node),
                           enclosing(node).endswith("__init__"), class_body(node)))

            if not isinstance(node, ast.Call):
                continue
            func = node.func
            setter = (isinstance(func, ast.Name) and func.id in SETTER_NAMES) or (
                isinstance(func, ast.Attribute) and func.attr in SETTER_NAMES)
            if setter and len(node.args) >= 2:
                is_setattr = isinstance(func, ast.Name) and func.id == "setattr"
                # `setattr(receiver, name, value)` names the field in args[1]; the repo's
                # `_set_host(name, value)` wrapper names it in args[0] and always writes the host.
                name = node.args[1] if is_setattr else node.args[0]
                if isinstance(name, ast.Constant) and isinstance(name.value, str):
                    receiver = _receiver(node.args[0], class_of(node)) if is_setattr else "page"
                    emit(Write(name.value, module, node.lineno, receiver, ast.unparse(node),
                               enclosing(node), enclosing(node).endswith("__init__"), False))
            if _state_keyword_write(node):
                for keyword in node.keywords:
                    if keyword.arg:
                        emit(Write(keyword.arg, module, node.lineno, "PreviewState",
                                   f"{ast.unparse(func)}(... {keyword.arg}=...)", enclosing(node), False, False))
    return found


# -- the allowlist -------------------------------------------------------------------------------


def parse_allow(text: str) -> tuple[dict[tuple[str, str], str], list[str]]:
    """Parse `fact | module:line | reason` lines; comments start with `#`."""
    entries: dict[tuple[str, str], str] = {}
    problems: list[str] = []
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [part.strip() for part in line.split("|")]
        if len(parts) != 3:
            problems.append(f"allow line {number}: expected 'fact | module:line | reason': {line!r}")
            continue
        fact, site, reason = parts
        if not reason:
            problems.append(f"allow line {number}: no reason for {fact} at {site}")
            continue
        key = (fact, site)
        if key in entries:
            problems.append(f"allow line {number}: duplicate entry for {fact} at {site}")
        entries[key] = reason
    return entries, problems


# -- the gate ------------------------------------------------------------------------------------


@dataclass
class OwnershipReport:
    findings: list[str]
    notes: list[str]
    writes: dict[str, list[Write]]

    def text(self) -> str:
        return "\n".join(self.notes + self.findings)


def check_ownership(sources: dict[str, str], allow_text: str | None = None,
                    facts: tuple[FactOwner, ...] = FACTS) -> OwnershipReport:
    """The checker entry point: findings for every undeclared write, note for every allowed exception."""
    if allow_text is None:
        allow_text = ALLOW_PATH.read_text(encoding="utf-8")
    allow, findings = parse_allow(allow_text)
    writes = census(sources)
    notes: list[str] = []
    known = {owner.fact for owner in facts}
    discovered = {(write.fact, write.site) for group in writes.values() for write in group}

    for owner in facts:
        sites = writes.get(owner.fact, [])
        canonical = ROOT / owner.canonical
        source = sources.get(owner.canonical)
        if source is None and canonical.is_file():
            source = canonical.read_text(encoding="utf-8")
        if source is None or not re.search(rf"\b{re.escape(owner.fact)}\b", source):
            findings.append(f"{owner.fact}: canonical site {owner.canonical} no longer names the fact (stale)")
        for writer in owner.writers:
            if not any(write.module == writer and write.receiver == owner.receiver
                       and not write.construction and not write.descriptor for write in sites):
                findings.append(f"{owner.fact}: declared writer {writer} has no decision-time write "
                                f"on {owner.receiver} (stale writer)")
        for write in sorted(sites, key=lambda item: (item.module, item.line)):
            mine = (write.receiver == owner.receiver and write.module in owner.writers
                    and not write.construction and not write.descriptor)
            if mine:
                continue
            if (owner.fact, write.site) in allow:
                kind = "construction" if write.construction else "descriptor" if write.descriptor else "collision"
                notes.append(f"allowed {kind}: {write.site} writes {owner.fact} on {write.receiver} "
                             f"({write.spelling})")
                continue
            if write.construction:
                findings.append(f"{write.site}: construction write of {owner.fact} on {write.receiver} "
                                f"has no allowance")
            elif write.descriptor:
                findings.append(f"{write.site}: descriptor spelling of {owner.fact} on {write.receiver} "
                                f"has no allowance")
            elif write.receiver == owner.receiver:
                findings.append(f"{write.site}: second decision-time writer of {owner.fact} on {owner.receiver} "
                                f"(declared: {', '.join(owner.writers)})")
            else:
                findings.append(f"{write.site}: colliding same-name write of {owner.fact} on {write.receiver} "
                                f"(the fact hangs on {owner.receiver}); no allowance")

    for (fact, site), reason in sorted(allow.items()):
        if fact not in known:
            findings.append(f"allowlist names {fact}, which is not in the ownership table")
        if (fact, site) not in discovered:
            findings.append(f"allowlist entry {fact} at {site} no longer exists (stale site)")
    return OwnershipReport(findings, notes, writes)


# -- the tests -----------------------------------------------------------------------------------


def test_every_fact_declares_its_canonical_writer_receiver_and_reason():
    assert len({owner.fact for owner in FACTS}) == len(FACTS), "a fact is declared twice"
    for owner in FACTS:
        assert owner.canonical and owner.writers and owner.receiver and owner.why.strip(), owner


def test_every_declared_fact_has_one_writer_and_every_exception_is_declared():
    report = check_ownership(_live_sources())
    assert report.findings == [], "the ownership table broke:\n" + "\n".join(report.findings)
    # Construction and the descriptor are ALLOWED, but they are not silent: both must appear in the report.
    assert any("construction" in note for note in report.notes), "construction writes were not reported"
    assert any("descriptor" in note for note in report.notes), "the delegating descriptor was not reported"
    assert any("collision" in note for note in report.notes), "the widget's cache collision was not reported"


def test_the_three_generation_spellings_are_discovered_as_distinct_receivers():
    """The same name in four files is four facts; only the page's mint is a writer of the page's fact."""
    sites = list(census(_live_sources())["_result_generation"])

    def at(module: str, line: int):
        return next(write for write in sites if write.module == module and write.line == line)

    assert at("src.preview.use_cases.job", 52).receiver == "page"
    assert at("src.jobs.render_job", 127).receiver == "class:RenderJobController"
    # The widget's own cache was renamed `_painted_generation` (W5b), so the fourth spelling is gone from this fact:
    # what remains is the page's write, the canonical storage and the delegating descriptor.
    assert at("src.ui.tabs.ProcessTab", 1729).receiver == "descriptor:ProcessTab"
    page_writers = {write.module for write in sites
                    if write.receiver == "page" and not write.construction and not write.descriptor}
    assert page_writers == {"src.preview.use_cases.job"}, page_writers


def test_setattr_counts_as_an_attribute_store():
    """`setattr(host, "_preview_playback_token", None)` is a page write, not an invisible read."""
    writes = census(_live_sources())["_preview_playback_token"]
    assert any(write.module == "src.preview.port" and write.receiver == "page"
               and "setattr" in write.spelling for write in writes), writes


def test_host_set_and_set_are_visible_attribute_stores():
    """The two bridge wrappers spell the fact as a string; the census must see both as page writes."""
    source = (
        "class Follower:\n"
        "    def stamp(self, host):\n"
        "        self._set('_a_fact', 1)\n"
        "        self._host_set('_b_fact', 2)\n"
        "        self._set_host('_c_fact', 3)\n"
    )
    writes = census({"a.module": source})
    for fact in ("_a_fact", "_b_fact", "_c_fact"):
        assert any(write.fact == fact and write.receiver == "page" for write in writes[fact]), writes.get(fact)


def test_a_bridge_wrapper_second_writer_is_reported(tmp_path: Path):
    """Widening SETTER_NAMES is only worth it if a `_host_set` second writer makes the gate red."""
    live = _live_sources()
    assert check_ownership(live).findings == [], "the live tree must start green for this probe to mean anything"
    original = ROOT / "src" / "preview" / "display_bridge.py"
    copied = tmp_path / "display_bridge.py"
    copied.write_text(original.read_text(encoding="utf-8")
                      + "\n\ndef _ownership_probe_writer(bridge):\n"
                        "    bridge._host_set('_preview_file_origin', 'INPUT')\n",
                      encoding="utf-8")
    injected = dict(live)
    injected["src.preview.display_bridge"] = copied.read_text(encoding="utf-8")
    findings = check_ownership(injected).findings
    assert any("src.preview.display_bridge" in finding and "_preview_file_origin" in finding
               and "second decision-time writer" in finding for finding in findings), findings


def test_an_allowlist_entry_whose_site_is_gone_fails():
    stale = ALLOW_PATH.read_text(encoding="utf-8")
    stale += "\n_result_generation | src.preview.use_cases.job:99999 | a site that no longer exists\n"
    findings = check_ownership(_live_sources(), allow_text=stale).findings
    assert any("no longer exists" in finding for finding in findings), findings


def test_the_ownership_gate_can_be_shown_red(tmp_path: Path):
    """A gate that cannot fail pins nothing: copy a real module, inject a second writer, expect the finding."""
    live = _live_sources()
    assert check_ownership(live).findings == [], "the live tree must start green for this probe to mean anything"
    original = ROOT / "src" / "preview" / "use_cases" / "seek.py"
    copied = tmp_path / "seek.py"
    shutil.copyfile(original, copied)
    copied.write_text(copied.read_text(encoding="utf-8")
                      + "\n\ndef _ownership_probe_writer(tab):\n    tab._result_generation = 12345\n",
                      encoding="utf-8")
    injected = dict(live)
    injected["src.preview.use_cases.seek"] = copied.read_text(encoding="utf-8")
    findings = check_ownership(injected).findings
    assert any("src.preview.use_cases.seek" in finding and "_result_generation" in finding
               and "second decision-time writer" in finding for finding in findings), findings
