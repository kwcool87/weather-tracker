"""Regression tests for backtest/archive_prospective_audit.py."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from backtest.archive_prospective_audit import classify_record


def _row(issuance: datetime, valid_start: datetime, valid_end: datetime,
          hrrr_init: datetime = None) -> dict:
    out = {
        "issuance_utc":    issuance.isoformat(),
        "valid_start_utc": valid_start.isoformat(),
        "valid_end_utc":   valid_end.isoformat(),
    }
    if hrrr_init is not None:
        out["model_inits"] = {"hrrr": hrrr_init.isoformat()}
    return out


def test_strictly_prospective_valid_start_after_issuance():
    iu = datetime(2026, 12, 20, 10, tzinfo=timezone.utc)
    vs = iu + timedelta(hours=2)
    ve = iu + timedelta(hours=6)
    a = classify_record(_row(iu, vs, ve), previous_cycle=None)
    assert a["prospective_status"] == "strictly_prospective"


def test_in_period_valid_straddles_issuance():
    iu = datetime(2026, 12, 20, 10, tzinfo=timezone.utc)
    vs = iu - timedelta(hours=2)
    ve = iu + timedelta(hours=4)
    a = classify_record(_row(iu, vs, ve), previous_cycle=None)
    assert a["prospective_status"] == "in_period"


def test_historical_replay_valid_end_before_issuance():
    iu = datetime(2026, 12, 20, 10, tzinfo=timezone.utc)
    vs = iu - timedelta(hours=6)
    ve = iu - timedelta(hours=2)
    a = classify_record(_row(iu, vs, ve), previous_cycle=None)
    assert a["prospective_status"] == "historical_replay"


def test_input_age_hours_computed():
    iu = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    vs = iu + timedelta(hours=1)
    ve = iu + timedelta(hours=6)
    hrrr_init = iu - timedelta(hours=4)  # 4 hours stale
    a = classify_record(_row(iu, vs, ve, hrrr_init), previous_cycle=None)
    assert abs(a["input_age_hours"] - 4.0) < 1e-6


def test_update_novelty_no_previous():
    iu = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    vs = iu + timedelta(hours=1)
    ve = iu + timedelta(hours=6)
    a = classify_record(_row(iu, vs, ve), previous_cycle=None)
    assert a["update_novelty"] == "no_previous"


def test_update_novelty_fresh_cycle():
    iu = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    vs = iu + timedelta(hours=1)
    ve = iu + timedelta(hours=6)
    hrrr_init = iu - timedelta(hours=2)
    previous = (iu - timedelta(hours=6)).isoformat()  # different cycle
    a = classify_record(_row(iu, vs, ve, hrrr_init), previous_cycle=previous)
    assert a["update_novelty"] == "fresh_cycle"


def test_update_novelty_same_cycle_as_previous():
    iu = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    vs = iu + timedelta(hours=1)
    ve = iu + timedelta(hours=6)
    hrrr_init = iu - timedelta(hours=2)
    a = classify_record(_row(iu, vs, ve, hrrr_init),
                         previous_cycle=hrrr_init.isoformat())
    assert a["update_novelty"] == "same_cycle_as_previous"


def test_unparseable_row_handled():
    """Missing valid_start_utc → unparseable (not a crash)."""
    row = {"issuance_utc": datetime(2026, 12, 20, tzinfo=timezone.utc).isoformat()}
    a = classify_record(row, previous_cycle=None)
    assert a["prospective_status"] == "unparseable"


def test_input_age_uses_earliest_init():
    """When multiple models have inits, use the oldest."""
    iu = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    vs = iu + timedelta(hours=1)
    ve = iu + timedelta(hours=6)
    row = {
        "issuance_utc":    iu.isoformat(),
        "valid_start_utc": vs.isoformat(),
        "valid_end_utc":   ve.isoformat(),
        "model_inits": {
            "hrrr":      (iu - timedelta(hours=2)).isoformat(),
            "gfs":       (iu - timedelta(hours=8)).isoformat(),
            "gefs_mean": (iu - timedelta(hours=8)).isoformat(),
        },
    }
    a = classify_record(row, previous_cycle=None)
    assert abs(a["input_age_hours"] - 8.0) < 1e-6
