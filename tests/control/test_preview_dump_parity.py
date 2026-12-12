"""The control channel and the `preview: snapshot` line carry the same pane facts (W3).

The audit found 12 keys on one side and 13 on the other, with `not_ready` computed by the page and dropped by
`session.dump()`. The three verdict values now travel on both sides; this test is the key-set guard.
"""

from __future__ import annotations

import re
from pathlib import Path

from src.preview.session import DUMP_STATE_KEYS, PreviewSession

ROOT = Path(__file__).resolve().parents[2]
VERDICT_KEYS = {"not_ready", "band_s", "askable_s"}


def _keys(block: str) -> set[str]:
    return set(re.findall(r"[\"']([a-zA-Z_][a-zA-Z0-9_]*)[\"']\s*:", block))


def _page_source() -> str:
    return (ROOT / "src" / "ui" / "tabs" / "ProcessTab.py").read_text(encoding="utf-8")


def test_session_dump_serves_the_verdict_keys():
    assert VERDICT_KEYS <= set(DUMP_STATE_KEYS)
    session = PreviewSession()
    session.set_dump_source(lambda: {
        "kind": "queue_file", "duration": 406.74, "produced": 0.0, "played": 4.88,
        "playhead": 160.255, "finished": False,
        "not_ready": False, "band_s": 0.0, "askable_s": 406.74,
    })
    snapshot = session.dump()["snapshot"]
    for key in VERDICT_KEYS:
        assert key in snapshot, f"dump() dropped {key}"
    assert snapshot["band_s"] == 0.0
    assert snapshot["askable_s"] == 406.74
    assert snapshot["not_ready"] is False


def test_the_page_supplies_every_state_key_the_session_serves():
    source = _page_source()
    dump_facts = source.split("def _preview_dump_facts", 1)[1].split("\n    def ", 1)[0]
    supplied = _keys(dump_facts)
    assert set(DUMP_STATE_KEYS) <= supplied, (
        f"the page does not supply {sorted(set(DUMP_STATE_KEYS) - supplied)}")


def test_state_preview_and_the_snapshot_log_line_agree_on_the_keys():
    source = _page_source()
    snapshot_line = source.split("telemetry.note_snapshot(**{", 1)[1].split("\n        })", 1)[0]
    logged = _keys(snapshot_line)
    assert VERDICT_KEYS <= logged, "the snapshot line dropped a verdict value"
    assert set(DUMP_STATE_KEYS) <= logged, "the snapshot line and the dump use different vocabularies"
    assert VERDICT_KEYS <= set(DUMP_STATE_KEYS) <= logged
