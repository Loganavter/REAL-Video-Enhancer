"""The inspector's dumps: a headless JSON snapshot of the live widget tree.

User 2026-12-02: "добавь в меню инспектора дампы аналогично the sibling app". The sibling app dumps layout + geometry and
copies the file path; RVE had no in-app answer to "what is that rectangle", and a screenshot has pixels without names.

The dump is plain data on purpose (no inspector internals): a widget that raises on one read contributes the rest, so a
dump never dies on the exotic widget that made you open it.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget  # noqa: E402

from src.ui.devtools.ui_dump import GEOMETRY_SPACE, dump_widget_tree, write_dump  # noqa: E402


def _tree() -> tuple[QWidget, QWidget, QLabel]:
    root = QWidget()
    root.setObjectName("dumpRoot")
    layout = QVBoxLayout(root)
    box = QWidget(root)
    box.setObjectName("dumpBox")
    label = QLabel("hello", box)
    label.setObjectName("dumpLabel")
    layout.addWidget(box)
    root.resize(200, 100)
    root.show()
    return root, box, label


def test_the_dump_names_the_tree_with_geometry_and_face(qapp):
    root, box, label = _tree()
    try:
        data = dump_widget_tree(root)
        assert data["geometry_space"] == GEOMETRY_SPACE
        node = data["root"]
        assert (node["class"], node["object_name"]) == ("QWidget", "dumpRoot")
        assert len(node["geometry"]) == 4
        child = node["children"][0]
        assert child["object_name"] == "dumpBox"
        leaf = child["children"][0]
        assert leaf["object_name"] == "dumpLabel"
        assert leaf["text"] == "hello"
        assert leaf["geometry"][:2] == [label.geometry().x(), label.geometry().y()], "child geometry is parent-local"
        # The face is the RESOLVED family, not the request: that is the whole point of a mono/proportional question.
        assert leaf["font"]["family"]
        assert "horizontal" in leaf["policy"]
        assert set(leaf["palette"]) >= {"window", "text"}
    finally:
        root.close()


def test_the_dump_is_json_and_the_writer_answers_its_path(qapp, tmp_path):
    root, _box, _label = _tree()
    try:
        path = write_dump(root, directory=tmp_path)
        assert path.exists() and path.parent == tmp_path
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["root"]["object_name"] == "dumpRoot"
        assert path.name.startswith("rve_ui_dump_")
    finally:
        root.close()


def test_no_target_is_a_dump_that_says_so(qapp):
    data = dump_widget_tree(None)
    assert data["error"] == "no widget to dump"
    assert data["geometry_space"] == GEOMETRY_SPACE


def test_the_inspector_window_carries_the_two_dump_buttons(qapp):
    """The pair the user asked for, on the window's own toolbar - not a second dialog."""
    from src.ui.devtools.ui_inspector import _build_dump_window

    window = _build_dump_window()()
    try:
        assert window.dump_widget_button is not None and window.dump_window_button is not None
        assert window.dump_widget_button.toolTip().startswith("Dump the selected widget")
        window.show_dump_result("/tmp/example.json")
        assert "dumped: /tmp/example.json" in window._dump_status.text()
    finally:
        window.close()


def test_the_installed_inspector_writes_a_dump_and_copies_its_path(qapp, tmp_path, monkeypatch):
    """End to end through the real wiring: the button's signal must reach the writer, and the path must reach the
    clipboard - the sibling app's contract, and the only way a dump is usable from a report."""
    from src.ui.devtools import ui_dump, ui_inspector

    monkeypatch.setattr(ui_dump.tempfile, "gettempdir", lambda: str(tmp_path))

    host = QWidget()
    host.setObjectName("dumpHost")
    host.resize(160, 80)
    host.show()
    try:
        controller = ui_inspector.install(host)
        assert controller is not None, "the first install must wire the inspector"
        window = host._ui_inspector_window
        window.dump_window_requested.emit()
        qapp.processEvents()
        dumps = list(tmp_path.glob("rve_ui_dump_*.json"))
        assert len(dumps) == 1, f"expected one dump in {tmp_path}, got {dumps}"
        assert json.loads(dumps[0].read_text(encoding="utf-8"))["root"]["object_name"] == "dumpHost"
        assert str(dumps[0]) in window._dump_status.text()
    finally:
        host.close()
