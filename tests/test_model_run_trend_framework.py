"""Regression tests for backtest/model_run_trend_framework.py."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from backtest.model_run_trend_framework import (
    _hrrr_24h_total_for_window,
    _observed_window,
    _pearson_r,
    COMMON_FXX_WINDOW_H,
    MIN_CYCLES_PER_GROUP,
)


def test_pearson_r_perfect_positive():
    pairs = [(1, 2), (2, 4), (3, 6), (4, 8)]
    r = _pearson_r(pairs)
    assert abs(r - 1.0) < 1e-6


def test_pearson_r_perfect_negative():
    pairs = [(1, 8), (2, 6), (3, 4), (4, 2)]
    r = _pearson_r(pairs)
    assert abs(r + 1.0) < 1e-6


def test_pearson_r_zero_variance_x_returns_none():
    pairs = [(2, 1), (2, 2), (2, 3)]
    assert _pearson_r(pairs) is None


def test_pearson_r_too_few_returns_none():
    assert _pearson_r([(1, 2), (3, 4)]) is None


def test_hrrr_24h_total_single_hour_window():
    """A 1-hour window with fxx=1 covering it: total = APCP_srf[1] * MM_TO_IN."""
    fxx_vals = {1: 10.0}  # 10 mm cumulative
    init = datetime(2026, 11, 1, 0, tzinfo=timezone.utc)
    total = _hrrr_24h_total_for_window(fxx_vals, init, init, init + timedelta(hours=1))
    # diff_cumulative(fxx=1) → 10 mm → 10 * 0.0394 = 0.394"
    assert total is not None
    assert abs(total - 0.394) < 0.01


def test_hrrr_24h_total_insufficient_fxx_returns_none():
    """Window requires 3 hours but only 2 fxx values available."""
    fxx_vals = {1: 5.0, 2: 10.0}
    init = datetime(2026, 11, 1, 0, tzinfo=timezone.utc)
    total = _hrrr_24h_total_for_window(fxx_vals, init, init, init + timedelta(hours=3))
    assert total is None


def test_observed_window_sums_correctly():
    obs = {
        datetime(2026, 11, 1, 1, tzinfo=timezone.utc): 0.1,
        datetime(2026, 11, 1, 2, tzinfo=timezone.utc): 0.2,
        datetime(2026, 11, 1, 3, tzinfo=timezone.utc): 0.0,
    }
    start = datetime(2026, 11, 1, 0, tzinfo=timezone.utc)
    end = datetime(2026, 11, 1, 3, tzinfo=timezone.utc)
    assert abs(_observed_window(obs, start, end) - 0.3) < 1e-6


def test_observed_window_missing_hour_returns_none():
    obs = {
        datetime(2026, 11, 1, 1, tzinfo=timezone.utc): 0.1,
        # hour 2 missing
    }
    start = datetime(2026, 11, 1, 0, tzinfo=timezone.utc)
    end = datetime(2026, 11, 1, 3, tzinfo=timezone.utc)
    assert _observed_window(obs, start, end) is None


def test_common_fxx_window_is_short_enough_for_all_cycles():
    """COMMON_FXX_WINDOW_H must be <= min fxx coverage; HRRR cycles
    always have at least 6 fxx steps in this archive."""
    assert COMMON_FXX_WINDOW_H <= 6
    assert MIN_CYCLES_PER_GROUP >= 2
