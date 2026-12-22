"""Network preflight uses a TCP connect, not requests.head(timeout=1) (no real network/Qt)."""

from __future__ import annotations

import socket
import sys
from pathlib import Path

import pytest

_ROOT = str(Path(__file__).resolve().parents[2])
# App and backend are both `src` namespace packages; conftest puts backend first, so the app root goes
# first for this module (the house pattern in tests/layout/test_transport_row_plate.py).
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

from src import Util  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH


class _FakeSocket:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_network_check_uses_tcp_connect_to_the_url_host_and_port(monkeypatch):
    calls = []
    monkeypatch.setattr(socket, "create_connection", lambda address, timeout: calls.append((address, timeout)) or _FakeSocket())

    assert Util.networkCheck("https://pypi.org/") is True
    assert calls[0][0] == ("pypi.org", 443)
    assert calls[0][1] >= 2.0, "a 1 s budget produced false 'no internet' on a working host"


def test_network_check_reports_offline_when_connect_fails(monkeypatch):
    logs = []
    monkeypatch.setattr(socket, "create_connection", lambda address, timeout: (_ for _ in ()).throw(OSError("unreachable")))
    monkeypatch.setattr(Util, "log", lambda *args: logs.append(" ".join(str(a) for a in args)))

    assert Util.networkCheck("https://pypi.org/") is False
    assert "No internet connection available." in logs
    assert any("pypi.org" in line for line in logs)
