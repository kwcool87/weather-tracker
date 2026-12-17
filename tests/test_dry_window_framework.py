"""Regression tests for backtest/dry_window_framework.py."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from backtest.dry_window_framework import (
    _csi, _far, _pod, _persistence_hourly, _window_stats_for, _neg,
    MIN_WINDOW_H,
)
from backtest.scientific_verification import MatchedSample


def _make_sample(station: str, target_date: str,
                   f_hourly, o_hourly) -> MatchedSample:
    y, m, d = (int(x) for x in target_date.split("-"))
    issuance_utc = datetime(y, m, d, 1, tzinfo=timezone.utc)
    valid_start = datetime(y, m, d, 5, tzinfo=timezone.utc)
    valid_end = valid_start + timedelta(hours=24)
    return MatchedSample(
        issuance_utc=issuance_utc,
        station=station,
        target_date=target_date,
        valid_start_utc=valid_start,
        valid_end_utc=valid_end,
        forecast_lead_h=(valid_end - issuance_utc).total_seconds() / 3600,
        source_inits={"hrrr": issuance_utc - timedelta(hours=1)},
        predictions={
            "hrrr_hourly": f_hourly,
            "persistence_hourly": _persistence_hourly(o_hourly, prior_day_obs=None),
            "observed_hourly": o_hourly,
        },
        observed=sum(v for v in o_hourly if v is not None),
        partition="TRAIN",
        hourly_complete=True,
        meta={},
    )


def test_pod_far_csi_perfect_match():
    """Forecast == observed → POD=1, FAR=0, CSI=1."""
    dry = [0.0] * 8 + [0.1] * 4 + [0.0] * 12  # one 8h dry window + one 12h dry window
    s = _make_sample("CMH", "2026-11-01", dry, dry)
    assert _pod([s], "hrrr_hourly") == 1.0
    assert _far([s], "hrrr_hourly") == 0.0
    assert _csi([s], "hrrr_hourly") == 1.0


def test_pod_far_csi_total_mismatch():
    """Forecast = wet, observed = dry → POD=0 (window-level matching)."""
    wet = [0.1] * 24
    dry = [0.0] * 24
    s = _make_sample("CMH", "2026-11-01", wet, dry)
    # Observed has one 24h dry window; forecast has none
    # POD denom = hits (0) + misses (1) = 1 → POD = 0
    # FAR denom = hits (0) + false_alarms (0) = 0 → FAR = 0 (sentinel for undefined)
    # CSI denom = hits (0) + false_alarms (0) + misses (1) = 1 → CSI = 0
    assert _pod([s], "hrrr_hourly") == 0.0
    assert _csi([s], "hrrr_hourly") == 0.0


def test_persistence_baseline_no_prior_day_is_all_dry():
    """No prior-day observations → persistence baseline is all zeros."""
    series = _persistence_hourly([0.1] * 24, prior_day_obs=None)
    assert all(v == 0.0 for v in series)


def test_persistence_baseline_copies_prior_day():
    """Prior-day observations are returned unchanged for the baseline."""
    prior = [0.0] * 6 + [0.1] * 4 + [0.0] * 14
    series = _persistence_hourly([None] * 24, prior_day_obs=prior)
    assert series == prior


def test_window_stats_scoring_reproducible():
    """_window_stats_for returns counts; sum of windows across samples is additive."""
    dry = [0.0] * 24
    wet = [0.1] * 24
    s1 = _make_sample("CMH", "2026-11-01", dry, dry)
    s2 = _make_sample("CMH", "2026-11-02", wet, wet)
    pop = _window_stats_for([s1, s2], "hrrr_hourly")
    # s1: 1 forecast dry window (24h) + 1 observed dry window (24h) → hit=1
    # s2: 0 dry windows anywhere
    assert pop["hits"] == 1
    assert pop["false_alarms"] == 0
    assert pop["misses"] == 0


def test_neg_flips_sign():
    def f(xs): return 0.7
    assert _neg(f)(None) == -0.7


def test_min_window_h_excludes_short_runs():
    """A 2h dry run is below MIN_WINDOW_H=4 and should not be scored."""
    short_dry = [0.1] * 2 + [0.0] * 2 + [0.1] * 20  # only 2h dry in middle
    long_dry = [0.0] * 24
    # Forecast has 2h gap (ineligible); observed has full day dry → no hit, 1 miss
    s = _make_sample("CMH", "2026-11-01", short_dry, long_dry)
    pop = _window_stats_for([s], "hrrr_hourly")
    assert pop["hits"] == 0
    assert pop["misses"] >= 1
