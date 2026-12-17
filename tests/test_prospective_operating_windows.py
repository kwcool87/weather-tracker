"""Regression tests for prospective_operating_windows.py."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import prospective_operating_windows as pow_prospective


def test_compute_features_all_dry():
    hourly = [0.0, 0.005, 0.0, 0.0]
    f = pow_prospective.compute_features(hourly, 4)
    assert f["p_dry_hrrr"] == 1.0
    # log(sum + eps) = log(0.005 + 0.001) ≈ -5.1
    assert f["log_hrrr_precip"] < 0


def test_compute_features_wet_hour():
    hourly = [0.0, 0.02, 0.0, 0.0]
    f = pow_prospective.compute_features(hourly, 4)
    assert f["p_dry_hrrr"] == 0.0


def test_compute_features_insufficient_hours_returns_none():
    assert pow_prospective.compute_features([0.0, 0.0], 4) is None


def test_apply_horizon_model_matches_sigmoid():
    """Hand-verify: weights=[1, 0], bias=0, features={p_dry_hrrr: 1, ...}
    → sigmoid(1) ≈ 0.731."""
    model = {
        "feature_names": ["p_dry_hrrr", "log_hrrr_precip"],
        "weights":       [1.0, 0.0],
        "bias":          0.0,
    }
    feats = {"p_dry_hrrr": 1.0, "log_hrrr_precip": -5.0}
    p = pow_prospective.apply_horizon_model(feats, model)
    assert abs(p - 1.0 / (1.0 + math.exp(-1.0))) < 1e-6


def test_issue_records_rejects_future_publication():
    """Cycle whose publication is future → ValueError."""
    now = datetime(2026, 12, 20, 0, tzinfo=timezone.utc)
    future_cycle = now + timedelta(hours=2)
    with pytest.raises(ValueError, match="publication"):
        pow_prospective.issue_records_for_station(
            "CMH", future_cycle, now,
            hrrr_hourly_in=[0.0] * 12,
        )


def test_issue_records_returns_only_prospective_horizons():
    """Horizon whose valid_end <= now must be excluded (not prospective)."""
    from backtest.scientific_verification import source_availability_utc
    now = datetime.now(timezone.utc)
    cycle = now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=2)
    # Load real frozen models
    FROZEN = Path(__file__).resolve().parent.parent / "backtest" / "frozen_operating_window_models.json"
    if not FROZEN.exists():
        pytest.skip("frozen models not committed")
    records = pow_prospective.issue_records_for_station(
        "CMH", cycle, now,
        hrrr_hourly_in=[0.0] * 12,
    )
    # Every record's valid_end > now
    for r in records:
        ve = datetime.fromisoformat(r["valid_end_utc"])
        assert ve > now


def test_issue_records_shape():
    """Records have expected keys."""
    from backtest.scientific_verification import source_availability_utc
    FROZEN = Path(__file__).resolve().parent.parent / "backtest" / "frozen_operating_window_models.json"
    if not FROZEN.exists():
        pytest.skip("frozen models not committed")
    now = datetime.now(timezone.utc)
    cycle = now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=2)
    records = pow_prospective.issue_records_for_station(
        "CMH", cycle, now, hrrr_hourly_in=[0.0] * 12,
    )
    for r in records:
        assert r["variant_id"] == "op_window_hrrr_cal"
        assert r["family"] == "independent"
        assert r["algorithm_version"] == "op_win_hrrr_cal_v1"
        assert "probability_dry" in r
        assert 0.0 <= r["probability_dry"] <= 1.0
        assert abs(r["probability_dry"] + r["probability_wet"] - 1.0) < 1e-9
        assert r["status"] == "complete"


def test_horizons_h_matches_operating_windows_v2():
    """Must stay in sync with operating_windows_v2.HORIZONS_H."""
    from backtest.operating_windows_v2 import HORIZONS_H as V2_H
    for h in V2_H:
        assert h in pow_prospective.HORIZONS_H


def test_station_latlon_covers_tracker_stations():
    """All 5 tracker stations must have lat/lon."""
    for s in ("CMH", "DAY", "IND", "SPI", "FTCY"):
        assert s in pow_prospective.STATION_LATLON
