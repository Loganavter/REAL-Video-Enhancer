"""The identity split: a picture's producer is an INSTANCE, the result generation a RESULT-only fence.

The 2026-12-12 regression: a stopped pass minted a new generation on the hand-over, the queue item reopened on the
same decoder, and every INPUT frame it delivered was judged by the RESULT fence and refused. The pane stayed on the
rendered frame although a stopped pass shows its input. Here identity and validity are separate facts with separate
owners, and each gate reads the picture's declared ORIGIN before choosing which one applies.

Offscreen: a hand-built sink and a hand-built queue controller, no window, no decoder, no app construction.
"""

from __future__ import annotations

import ast
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.preview.frame import FrameRef  # noqa: E402
from src.preview.frame_key import FrameKey, next_instance_id  # noqa: E402
from src.preview.queue_pane import QueuePaneController  # noqa: E402
from src.preview.sink import FILE, QUEUE, PreviewSink  # noqa: E402

pytest.importorskip("PySide6")


# -- the vocabulary ---------------------------------------------------------------------------------


def test_instance_ids_start_at_one_are_unique_and_monotonic():
    """One id per construction, never reused; two threads cannot mint the same identity."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        issued = list(pool.map(lambda _: next_instance_id(), range(200)))
    assert min(issued) >= 1, "ids start at 1"
    assert len(set(issued)) == len(issued), "no id is ever reused"
    assert sorted(issued) == list(range(min(issued), min(issued) + len(issued))), "every id in the range is issued once"
    assert next_instance_id() > max(issued), "the next issue is greater than every previous one"


def test_frame_key_carries_only_the_identity_and_the_moment():
    key = FrameKey(source=QUEUE, instance=7, moment=12.5)
    assert (key.source, key.instance, key.moment) == (QUEUE, 7, 12.5)
    assert key == FrameKey(QUEUE, 7, 12.5), "it is a value, not an object with state"


# -- the sink's origin gate -------------------------------------------------------------------------


def _sink(active, serial):
    """A sink over one active source and a mutable page generation; records the commits' effective epochs."""
    painted: list[int] = []

    def commit(moment, image, generation):
        painted.append(int(generation))

    return (PreviewSink(active_source=lambda: active[0], current_serial=lambda: serial[0], commit=commit),
            painted)


def _frame(origin, serial, instance=1, source=QUEUE, moment=7.5):
    """A picture with the stamp the producers put beside the passport (origin + instance + epoch)."""
    return SimpleNamespace(source=source, serial=serial, pts=moment, origin=origin,
                           instance_id=instance, seek_answer=None, path_key=None)


def test_a_reused_decoders_input_frame_is_admitted_after_the_generation_moved():
    """The killed pass: the same decoder, an older frame, a generation that climbed - the INPUT still paints."""
    active, serial = [QUEUE], [2]
    sink, painted = _sink(active, serial)
    reused = next_instance_id()
    assert sink.present(QUEUE, frame=_frame("INPUT", 2, instance=reused)) is True

    serial[0] = 57                       # seek/sweep mints forever after the pass stopped
    assert sink.present(QUEUE, frame=_frame("INPUT", 2, instance=reused, moment=9.0)) is True
    assert painted == [2, 57], "the INPUT frame's epoch is the pane's current value, for the record only"


def test_an_input_with_a_stale_epoch_is_admitted_because_the_epoch_is_not_its_gate():
    active, serial = [QUEUE], [201]
    sink, painted = _sink(active, serial)
    assert sink.present(QUEUE, frame=_frame("INPUT", 3, moment=1.0)) is True
    assert painted == [201]


def test_a_result_with_a_stale_epoch_is_refused():
    """A RESULT is gated on the epoch it was produced under, so an older answer cannot paint over a new one."""
    active, serial = [FILE], [5]
    sink, painted = _sink(active, serial)
    instance = next_instance_id()
    assert sink.present(FILE, frame=_frame("RESULT", 4, instance=instance, source=FILE)) is False
    assert painted == [], "the stale RESULT never reached the pane"
    assert sink.dropped(FILE) == 1


def test_a_result_with_the_current_epoch_and_instance_is_admitted():
    active, serial = [FILE], [5]
    sink, painted = _sink(active, serial)
    instance = next_instance_id()
    assert sink.present(FILE, frame=_frame("RESULT", 5, instance=instance, source=FILE)) is True
    assert painted == [5]


def test_an_unknown_origin_is_refused_fail_closed():
    """No origin, or an origin that is neither INPUT nor RESULT, is never admitted by a fallback."""
    active, serial = [QUEUE], [5]
    sink, painted = _sink(active, serial)
    assert sink.present(QUEUE, frame=_frame("NO_SUCH_ORIGIN", 5)) is False
    frame = FrameRef(source=QUEUE, serial=5, pts=1.0)   # no declaration at all, and no source default
    sink2, _ = _sink(active, serial)
    assert sink2.present("stranger", frame=frame) is False
    assert painted == [], "an undeclared picture never painted"


def test_the_origin_refusal_names_its_why_once(monkeypatch):
    """The new code is a log field, so the vocabulary it adds is pinned by a test."""
    from src.preview.transport import telemetry

    events: list[tuple] = []
    monkeypatch.setattr(telemetry, "event", lambda kind, **fields: events.append((kind, fields)))
    active, serial = [QUEUE], [5]
    sink, _ = _sink(active, serial)

    assert sink.present(QUEUE, frame=_frame("BOGUS", 5)) is False
    assert sink.present(QUEUE, frame=_frame("BOGUS", 5)) is False   # one line per (source, active, why) change
    drops = [fields for kind, fields in events if kind == "sink drop" and fields.get("why") == "origin"]
    assert len(drops) == 1, f"the unknown-origin refusal must be named once: {events}"
    assert sink.dropped(QUEUE) == 2


# -- the queue gate's instance identity -------------------------------------------------------------


class _QueueHost:
    """The three calls `on_frame` makes: the user's permission, the page epoch, the publication hooks."""

    def __init__(self, generation: int) -> None:
        self.generation_value = generation
        self.pictures: list[tuple] = []
        self.painted: list[tuple] = []

    def facts(self):
        return SimpleNamespace(has_sink=False)

    def generation(self) -> int:
        return self.generation_value

    def show_picture(self, source, moment, image, **kwargs) -> None:
        self.pictures.append((source, moment, kwargs.get("epoch")))

    def observe_painted(self, moment, index) -> None:
        self.painted.append((moment, index))

    def push_state(self) -> None:
        return None


def _raw_frame():
    return SimpleNamespace(buffer=bytes(12), width=2, height=2, stride=6, pts=7.5, index=0)


def test_the_current_decoders_frame_is_admitted_and_a_replaced_instances_is_not():
    host = _QueueHost(generation=57)
    controller = QueuePaneController(host)
    controller._queue_pane_owns = True
    current = object()
    controller._queue_pane_decoder = current

    controller.on_frame(_raw_frame(), producer=current, instance_id=11)
    assert len(host.pictures) == 1, "the current instance's INPUT frame survives every mint"
    controller.on_frame(_raw_frame(), producer=object(), instance_id=12)
    assert len(host.pictures) == 1, "a replaced instance's queued frame is refused by instance"


def test_the_file_gates_refusal_line_names_origin_and_the_instance(monkeypatch):
    """`producer dropped` keeps its two whys; `epoch=` now prints the instance id and `origin=` is named."""
    from src.preview.file_bridge import _FileFollower
    from src.preview.transport import telemetry

    events: list[tuple] = []
    monkeypatch.setattr(telemetry, "event", lambda kind, **fields: events.append((kind, fields)))
    follower = _FileFollower(SimpleNamespace(generation=lambda: 5))

    follower._on_frame(object(), "tail", epoch=5, origin="RESULT", instance_id=11, current_instance=12)
    follower._on_frame(object(), "tail", epoch=4, origin="RESULT", instance_id=13, current_instance=13)
    drops = [fields for kind, fields in events if kind == "producer dropped"]
    assert [fields["why"] for fields in drops] == ["instance", "epoch"]
    assert all(fields["origin"] == "RESULT" and fields["epoch"] in (11, 13) and fields["pane_epoch"] == 5
               for fields in drops), f"the refusal line must name the origin and print the instance: {drops}"


def test_the_file_gates_epoch_fence_applies_to_results_only(monkeypatch):
    """An INPUT picture's stale epoch is not this gate's business; the instance is its identity."""
    from src.preview.file_bridge import _FileFollower
    from src.preview.transport import telemetry

    events: list[tuple] = []
    monkeypatch.setattr(telemetry, "event", lambda kind, **fields: events.append((kind, fields)))
    pane = SimpleNamespace(set_result=lambda picture: None, set_progress=lambda **kwargs: None)
    host = SimpleNamespace(generation=lambda: 5, pane=lambda: pane,
                           commit_planes=lambda *args, **kwargs: None)
    follower = _FileFollower(host)
    frame = SimpleNamespace(buffer=bytes(12), width=2, height=2, stride=6, pts=1.0, format="rgb24")
    follower._on_frame(frame, "file", epoch=1, origin="INPUT", instance_id=7, current_instance=7)
    assert [fields for kind, fields in events if kind == "producer dropped"] == [], (
        "a stale epoch on an INPUT picture must not be refused here")


# -- the one-writer census -------------------------------------------------------------------------


def _is_page_receiver(node: ast.AST, port_names: set[str]) -> bool:
    """A receiver that denotes the page: a `tab`/`page`/`host` parameter, `self._host` (possibly nested), or a port."""
    if isinstance(node, ast.Name):
        return node.id in {"tab", "page", "host"} or node.id in port_names
    if isinstance(node, ast.Attribute) and node.attr == "_host":
        value = node.value
        return ((isinstance(value, ast.Name) and value.id == "self")
                or _is_page_receiver(value, port_names))
    return False


def _page_writes(tree: ast.Module, port_names: set[str]) -> list[str]:
    """Writes of the PAGE's result generation: `<page>._result_generation = ...` or `setattr(<page>, ...)`."""
    writes: list[str] = []
    for node in ast.walk(tree):
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            targets = [node.target]
        for target in targets:
            if (isinstance(target, ast.Attribute) and target.attr == "_result_generation"
                    and _is_page_receiver(target.value, port_names)):
                writes.append(ast.unparse(target))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setattr"
                and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == "_result_generation"
                and _is_page_receiver(node.args[0], port_names)):
            writes.append("setattr(" + ast.unparse(node.args[0]) + ", '_result_generation', ...)")
    return writes


def _page_generation_writers():
    found = []
    for path in sorted((_ROOT / "src").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        port_names = set()
        for node in ast.walk(tree):
            if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name) and node.value.func.id == "PreviewHostPort"):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        port_names.add(target.id)
        for write in _page_writes(tree, port_names):
            found.append((path.relative_to(_ROOT).as_posix(), write))
    return found


def test_only_next_result_generation_writes_the_pages_result_generation():
    """The page's epoch has ONE writer; same-named fields on OTHER objects are not this fact.

    Three attributes share the name but not the user, and are deliberately left for W4's ownership census:
    ``src/preview/widgets/video_preview.py:247,440`` (the widget's painted-generation cadence counter),
    ``src/jobs/render_job.py:65`` (the job controller's backing field, initialised once), and
    ``src/ui/tabs/ProcessTab.py:1703`` (the descriptor that exposes that backing field as the page's attribute).
    The census matches the RECEIVER, so a second write through a page/host/port is caught without judging them.
    """
    found = _page_generation_writers()
    assert sorted(set(found)) == [("src/preview/use_cases/job.py", "tab._result_generation")], (
        f"the page's result generation must have one writer: {found}")


def test_the_census_detects_a_second_page_writer_through_a_setattr_spelling():
    """The detector is a probe, not a promise: a second page write, spelled either way, must fail it."""
    synthetic = ast.parse(
        "def mint(page, host, value):\n"
        "    page._result_generation = value\n"
        "    setattr(host, '_result_generation', value)\n"
        "    self._result_generation = value\n"
    )
    writes = _page_writes(synthetic, set())
    assert writes == ["page._result_generation",
                      "setattr(host, '_result_generation', ...)"], (
        f"only page writes count; the producer's own field must not be mistaken for one: {writes}")


def test_only_next_result_generation_calls_the_mint_seam():
    callers = []
    for path in sorted((_ROOT / "src").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "minted"):
                callers.append(path.relative_to(_ROOT).as_posix())
    assert sorted(set(callers)) == ["src/preview/use_cases/job.py"], (
        f"the port's mint seam has a second caller: {callers}")
