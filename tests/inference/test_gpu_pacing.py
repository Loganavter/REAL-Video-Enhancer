"""Offscreen proof of the GPU yield: the arithmetic, the env switch and the sleep itself.

The desktop-freeze question is answered on a GPU render (LIVE-PROOF WANTED in DONE.md); these rows pin the mechanism:
off by default, clamped, and a sleep only when asked - so a render can never be paced by accident.
"""
from __future__ import annotations

import math

import pytest

from backend.rve_backend.utils import GpuPacing as gp


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    monkeypatch.delenv(gp.YIELD_ENV, raising=False)


def test_off_by_default(monkeypatch):
    assert gp.yield_percent() == 0.0
    slept = []
    monkeypatch.setattr(gp.time, "sleep", lambda seconds: slept.append(seconds))
    assert gp.pace(0.25) == 0.0
    assert slept == [], "an unset env must never sleep"


@pytest.mark.parametrize("value,expected", [
    ("5", 5.0), ("0.5", 0.5), ("50", 50.0), ("999", 50.0),
    ("-3", 0.0), ("nan", 0.0), ("", 0.0), ("abc", 0.0),
])
def test_the_percentage_is_parsed_and_clamped(monkeypatch, value, expected):
    monkeypatch.setenv(gp.YIELD_ENV, value)
    assert gp.yield_percent() == expected


def test_the_sleep_is_the_frames_own_share(monkeypatch):
    assert gp.yield_seconds(0.250, 5.0) == pytest.approx(0.0125)
    assert gp.yield_seconds(0.0, 5.0) == 0.0
    assert gp.yield_seconds(0.250, 0.0) == 0.0
    assert gp.yield_seconds(0.250, 999.0) == pytest.approx(0.125)   # clamped to MAX_PERCENT
    assert math.isclose(gp.yield_seconds(-1.0, 5.0), 0.0)


def test_pace_sleeps_exactly_the_share(monkeypatch):
    monkeypatch.setenv(gp.YIELD_ENV, "10")
    slept = []
    monkeypatch.setattr(gp.time, "sleep", lambda seconds: slept.append(seconds))
    assert gp.pace(0.200) == pytest.approx(0.020)
    assert slept == [pytest.approx(0.020)]
