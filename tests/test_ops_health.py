"""Regression tests for backtest/ops_health.py."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from backtest.ops_health import _status_bucket, STALE_MINUTES


def test_status_fresh_when_within_window():
    now = datetime(2026, 12, 19, 12, tzinfo=timezone.utc)
    s, age = _status_bucket(now - timedelta(minutes=30), 90, now)
    assert s == "FRESH"
    assert abs(age - 30) < 0.1


def test_status_stale_when_1x_to_3x_window():
    now = datetime(2026, 12, 19, 12, tzinfo=timezone.utc)
    s, age = _status_bucket(now - timedelta(minutes=120), 90, now)
    assert s == "STALE"
    assert abs(age - 120) < 0.1


def test_status_missing_when_beyond_3x_window():
    now = datetime(2026, 12, 19, 12, tzinfo=timezone.utc)
    s, age = _status_bucket(now - timedelta(minutes=300), 90, now)
    assert s == "MISSING"
    assert abs(age - 300) < 0.1


def test_status_no_data_when_latest_none():
    now = datetime(2026, 12, 19, 12, tzinfo=timezone.utc)
    s, age = _status_bucket(None, 90, now)
    assert s == "NO_DATA"
    assert age is None


def test_stale_minutes_covers_all_components():
    for k in ("live_tracker", "prospective_engine", "prospective_opwin",
                "prospective_spatial", "mrms", "iem", "nbm"):
        assert k in STALE_MINUTES
        assert STALE_MINUTES[k] > 0
