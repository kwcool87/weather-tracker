"""Regression tests for backtest/sub_daily_prospective_verification.py."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from backtest.sub_daily_prospective_verification import (
    _observed_accum_over_period,
    OBS_STATIONS,
    EVENT_THRESHOLDS,
)


def test_observed_accum_full_hour_window():
    """Full 3h window with all hours present → sum = all."""
    obs = {
        datetime(2026, 12, 15, 10, tzinfo=timezone.utc): 0.05,
        datetime(2026, 12, 15, 11, tzinfo=timezone.utc): 0.10,
        datetime(2026, 12, 15, 12, tzinfo=timezone.utc): 0.00,
    }
    vs = datetime(2026, 12, 15, 9, tzinfo=timezone.utc)
    ve = datetime(2026, 12, 15, 12, tzinfo=timezone.utc)
    total, have, expected = _observed_accum_over_period(obs, vs, ve)
    assert have == 3
    assert expected == 3
    assert abs(total - 0.15) < 1e-6


def test_observed_accum_missing_hour_still_reports_partial():
    """Partial coverage returns the partial sum; caller enforces completeness."""
    obs = {
        datetime(2026, 12, 15, 10, tzinfo=timezone.utc): 0.05,
        # 11 missing
        datetime(2026, 12, 15, 12, tzinfo=timezone.utc): 0.00,
    }
    vs = datetime(2026, 12, 15, 9, tzinfo=timezone.utc)
    ve = datetime(2026, 12, 15, 12, tzinfo=timezone.utc)
    total, have, expected = _observed_accum_over_period(obs, vs, ve)
    assert have == 2
    assert expected == 3
    assert abs(total - 0.05) < 1e-6


def test_observed_accum_ftcy_offset_valid_start():
    """Sub-hour-aligned valid_start is handled: hour marks fall in (vs, ve]."""
    obs = {
        datetime(2026, 12, 15, 14, tzinfo=timezone.utc): 0.03,
    }
    vs = datetime(2026, 12, 15, 13, 15, tzinfo=timezone.utc)
    ve = datetime(2026, 12, 15, 14, 15, tzinfo=timezone.utc)
    total, have, expected = _observed_accum_over_period(obs, vs, ve)
    assert have == 1
    assert expected == 1
    assert abs(total - 0.03) < 1e-6


def test_obs_stations_excludes_ftcy():
    """FTCY has no ASOS; sub-daily scoring must only use CMH/DAY/IND/SPI."""
    assert "FTCY" not in OBS_STATIONS
    for s in ("CMH", "DAY", "IND", "SPI"):
        assert s in OBS_STATIONS


def test_event_thresholds_covers_measurable():
    """Must include at least 0.01" (measurable) and 0.10" (minor event)."""
    assert 0.01 in EVENT_THRESHOLDS
    assert 0.10 in EVENT_THRESHOLDS


def test_observed_accum_zero_hour_window_returns_none_when_empty():
    """A valid_end == valid_start window spans 0 expected hours; return None."""
    obs = {}
    vs = datetime(2026, 12, 15, 9, tzinfo=timezone.utc)
    ve = datetime(2026, 12, 15, 9, tzinfo=timezone.utc)
    total, have, expected = _observed_accum_over_period(obs, vs, ve)
    # No obs at all → None
    assert total is None
