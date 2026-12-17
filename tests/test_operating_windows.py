"""Regression tests for backtest/operating_windows.py."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from backtest.operating_windows import (
    _observed_window_dry,
    _p_dry_from_hrrr_deterministic,
    _p_dry_persistence,
    _prior_day_hourly_from_obs,
    _brier_window,
    _false_assurance_rate,
    DRY_HOURLY_THRESHOLD_IN,
    HORIZONS_H,
    OBS_STATIONS,
)
from backtest.scientific_verification import MatchedSample


def test_p_dry_hrrr_all_zero_hours_returns_one():
    """A perfectly dry HRRR forecast gives P(dry)=1 at any horizon."""
    series = [0.0] * 24
    for N in HORIZONS_H:
        assert _p_dry_from_hrrr_deterministic(series, N) == 1.0


def test_p_dry_hrrr_one_wet_hour_returns_zero():
    """A single wet hour inside the window → P(dry)=0."""
    series = [0.0, 0.0, 0.05, 0.0, 0.0, 0.0]
    # Horizon 1 and 2 are dry; horizon 4+ hit the wet hour.
    assert _p_dry_from_hrrr_deterministic(series, 1) == 1.0
    assert _p_dry_from_hrrr_deterministic(series, 2) == 1.0
    assert _p_dry_from_hrrr_deterministic(series, 4) == 0.0
    assert _p_dry_from_hrrr_deterministic(series, 6) == 0.0


def test_p_dry_hrrr_insufficient_data_returns_none():
    """A series shorter than N returns None, not a guess."""
    series = [0.0, 0.0]
    assert _p_dry_from_hrrr_deterministic(series, 4) is None


def test_p_dry_hrrr_none_in_series_returns_none():
    series = [0.0, None, 0.0, 0.0]
    assert _p_dry_from_hrrr_deterministic(series, 3) is None


def test_p_dry_persistence_four_dry_four_wet_slots():
    """8 same-hour slots, 4 dry and 4 wet → P=0.5."""
    prior = [0.0, 0.0, 0.0, 0.0, 0.05, 0.05, 0.05, 0.05] + [0.0] * 16
    # Start at hour 0, N=8: 4 dry + 4 wet → 0.5
    assert _p_dry_persistence(prior, 0, 8) == 0.5


def test_p_dry_persistence_wraps_at_24h_boundary():
    """Requesting N hours past slot 23 returns None (no wrap)."""
    prior = [0.0] * 20
    assert _p_dry_persistence(prior, 18, 4) is None


def test_observed_window_dry_detects_wet_hour():
    obs = {
        datetime(2026, 11, 1, 1, tzinfo=timezone.utc): 0.0,
        datetime(2026, 11, 1, 2, tzinfo=timezone.utc): 0.05,
        datetime(2026, 11, 1, 3, tzinfo=timezone.utc): 0.0,
    }
    issuance = datetime(2026, 11, 1, 0, tzinfo=timezone.utc)
    assert _observed_window_dry(obs, issuance, 3) is False


def test_observed_window_dry_returns_true_when_all_dry():
    obs = {
        datetime(2026, 11, 1, 1, tzinfo=timezone.utc): 0.0,
        datetime(2026, 11, 1, 2, tzinfo=timezone.utc): 0.0,
        datetime(2026, 11, 1, 3, tzinfo=timezone.utc): 0.0,
    }
    issuance = datetime(2026, 11, 1, 0, tzinfo=timezone.utc)
    assert _observed_window_dry(obs, issuance, 3) is True


def test_observed_window_dry_missing_hour_returns_none():
    obs = {
        datetime(2026, 11, 1, 1, tzinfo=timezone.utc): 0.0,
        # hour 2 missing
    }
    issuance = datetime(2026, 11, 1, 0, tzinfo=timezone.utc)
    assert _observed_window_dry(obs, issuance, 3) is None


def test_prior_day_hourly_returns_24_entries_when_complete():
    anchor = datetime(2026, 11, 2, 12, tzinfo=timezone.utc)
    obs = {}
    # Need hours anchor-24h+1 .. anchor-1h → 24 hour marks
    for h in range(24):
        t = anchor - timedelta(hours=23 - h)
        obs[t.replace(minute=0, second=0, microsecond=0)] = 0.01 * h
    prior = _prior_day_hourly_from_obs(obs, anchor)
    assert prior is not None
    assert len(prior) == 24


def test_brier_window_metric_pairs_predictions_with_obs():
    s = MatchedSample(
        issuance_utc=datetime(2026, 11, 1, tzinfo=timezone.utc),
        station="CMH", target_date="2026-11-01:iu0000:h1",
        valid_start_utc=datetime(2026, 11, 1, tzinfo=timezone.utc),
        valid_end_utc=datetime(2026, 11, 1, 1, tzinfo=timezone.utc),
        forecast_lead_h=1.0,
        source_inits={"hrrr": datetime(2026, 11, 1, tzinfo=timezone.utc)
                        - timedelta(hours=1)},
        predictions={"p_dry_hrrr_1h": 1.0},
        observed=1.0,
        partition="TRAIN",
        hourly_complete=True,
        meta={"obs_dry_per_horizon": {"dry_1h": True}},
    )
    # Forecast = 1.0 (dry), observed = dry → Brier = 0
    assert _brier_window("p_dry_hrrr_1h", 1, "dry_1h")([s]) == 0.0


def test_false_assurance_rate_counts_only_called_dry():
    """P_dry >= 0.9 called dry; rain → false assurance."""
    s1 = MatchedSample(
        issuance_utc=datetime(2026, 11, 1, tzinfo=timezone.utc),
        station="CMH", target_date="a",
        valid_start_utc=datetime(2026, 11, 1, tzinfo=timezone.utc),
        valid_end_utc=datetime(2026, 11, 1, 1, tzinfo=timezone.utc),
        forecast_lead_h=1.0, source_inits={}, hourly_complete=True,
        predictions={"p_dry_hrrr_1h": 0.95},
        observed=0.0, partition="TRAIN",
        meta={"obs_dry_per_horizon": {"dry_1h": False}},  # rain
    )
    s2 = MatchedSample(
        issuance_utc=datetime(2026, 11, 1, tzinfo=timezone.utc),
        station="CMH", target_date="b",
        valid_start_utc=datetime(2026, 11, 1, tzinfo=timezone.utc),
        valid_end_utc=datetime(2026, 11, 1, 1, tzinfo=timezone.utc),
        forecast_lead_h=1.0, source_inits={}, hourly_complete=True,
        predictions={"p_dry_hrrr_1h": 1.0},
        observed=1.0, partition="TRAIN",
        meta={"obs_dry_per_horizon": {"dry_1h": True}},
    )
    # 2 samples called dry; 1 rains → FA = 0.5
    rate = _false_assurance_rate("p_dry_hrrr_1h", "dry_1h")([s1, s2])
    assert rate == 0.5


def test_obs_stations_excludes_ftcy_in_operating_windows():
    assert "FTCY" not in OBS_STATIONS
